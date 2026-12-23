import lightning as L
import torch 
import math
import inspect
from model.Qwen3 import Qwen3Model
from model.config_loader import get_model_config
from model.tokenizer import Qwen3Tokenizer, load_tokenizer
from model.utils import calc_loss_batch, generate_and_print_sample , chunked_cross_entropy
from torch.nn.utils import clip_grads_with_norm_, get_total_norm
from time import perf_counter

from model.muon import Muon

class QwenModel(L.LightningModule) : 
    def __init__(self,config) : 
        super().__init__()
        self.config=config
        self.model = Qwen3Model(get_model_config(config))
        self.model.compile()
        self.token_seen=0
        self.tokenizer = load_tokenizer(config)
        self.start_context=config.training.generate_sample.start_context
        self.context_length=config.model.context_length
        self.save_hyperparameters()
        self.automatic_optimization=False
        # to record the training metrics 
        self.accumulation_steps = int(config.training.get("accumulation_steps", 1))
        self.max_grad_norm = float(config.training.optimizer_kwargs.grad_clip)

        self.logical_updates = 0
        self.skipped_updates = 0
        self.clipped_updates = 0

        self._micro_batches = 0
        self._window_tokens = 0
        self._window_loss = 0.0

    def forward(self, inputs): 
        return self.model(inputs)


    def training_step(self, batch, batch_idx):
        inputs, targets = batch
        loss = calc_loss_batch(inputs, targets, self.model, inputs.device)
        # hidden = self.model(inputs, return_hidden=True)
        # loss = chunked_cross_entropy(hidden, targets, self.model.out_head.weight)

        tokens = targets.numel()
        self.token_seen += tokens
        self._window_tokens += tokens
        self._window_loss += loss.detach().float()
        self._micro_batches += 1
        self.manual_backward(loss / self.accumulation_steps)

        if self._micro_batches < self.accumulation_steps:
            return loss.detach()

        optimizers = self.optimizers()
        parameters = [p for p in self.model.parameters() if p.grad is not None]
        grad_norm = get_total_norm([p.grad for p in parameters])
        mean_loss = self._window_loss / self._micro_batches

        loss_ok, grad_ok = torch.isfinite(
            torch.stack((mean_loss, grad_norm))
        ).tolist()
        skipped = not (loss_ok and grad_ok)

        metrics = {
            "update_skipped": float(skipped),
            "nonfinite_loss": float(not loss_ok),
            "nonfinite_grad_norm": float(not grad_ok),
        }

        if skipped:
            self.skipped_updates += 1
            self.print(f"Skipped update: finite loss={loss_ok}, finite grad norm={grad_ok}")
        else:
            for name, optimizer in zip(("adamw", "muon"), optimizers):
                for index, group in enumerate(optimizer.param_groups):
                    metrics[f"lr/{name}/group_{index}"] = group["lr"]

            clipped = int((grad_norm > self.max_grad_norm).item())
            clip_grads_with_norm_(parameters, self.max_grad_norm, grad_norm)

            for optimizer in optimizers:
                optimizer.step()
            for scheduler in self.lr_schedulers():
                scheduler.step()

            self.logical_updates += 1
            self.clipped_updates += clipped
            metrics.update(
                train_loss=mean_loss,
                grad_norm_before_clip=grad_norm,
                grad_clipped=float(clipped),
                clipping_frequency=self.clipped_updates / self.logical_updates,
                tokens_per_update=float(self._window_tokens),
            )

        for optimizer in optimizers:
            optimizer.zero_grad(set_to_none=True)
        self._micro_batches = 0
        self._window_tokens = 0
        self._window_loss = 0.0

        metrics.update(
            logical_updates=float(self.logical_updates),
            tokens_seen=float(self.token_seen),
            skipped_updates=float(self.skipped_updates),
        )
        metrics.update(self.performance_metrics())
        self.log_dict(metrics, on_step=True, on_epoch=False)
        paired_updates = self.global_step // len(optimizers)
        if not skipped and paired_updates % 100 == 0:
            total_updates = self.trainer.max_steps // len(optimizers)
            rate = metrics.get("perf/tokens_per_second")
            throughput = f" | Training {rate:,.0f} tokens/s" if rate is not None else ""

            self.print(
                f"Paired updates {paired_updates:,}/{total_updates:,} | "
                f"Tokens since launch {self.token_seen:,}"
                f"{throughput}"
            )
        return mean_loss if loss_ok else None

    def on_train_start(self):
        self._performance_start = None
        self._measure_after = self.logical_updates + 5
        self._performance_window = 1

    def on_validation_start(self):
        self._performance_start = None

    def performance_metrics(self):
        if self.logical_updates < self._measure_after:
            return {}

        attempts = self.logical_updates + self.skipped_updates
        start = self._performance_start
        if start is not None and attempts - start[3] < self._performance_window:
            return {}

        cuda = self.device.type == "cuda"
        if cuda:
            torch.cuda.synchronize(self.device)

        metrics = {}
        if start is not None:
            start_time, start_tokens, start_updates, _ = start
            seconds = perf_counter() - start_time
            tokens = self.token_seen - start_tokens
            updates = self.logical_updates - start_updates

            # metrics["perf/tokens_per_second"] = tokens / seconds
            metrics.update(
                        {
                            "perf/window_seconds": seconds,
                            "perf/window_tokens": tokens,
                            "perf/window_updates": updates,
                            "perf/tokens_per_second": tokens / seconds,
                        }
                                )
            if updates:
                metrics["perf/seconds_per_update"] = seconds / updates       

            if cuda:
                gib = 1024**3
                metrics["perf/peak_allocated_gib"] = (
                    torch.cuda.max_memory_allocated(self.device) / gib
                )
                metrics["perf/peak_reserved_gib"] = (
                    torch.cuda.max_memory_reserved(self.device) / gib
                )

        if cuda:
            torch.cuda.reset_peak_memory_stats(self.device)

        self._performance_start = (
            perf_counter(), self.token_seen, self.logical_updates, attempts
        )
        return metrics

    def validation_step(self, batch, batch_idx):
        inputs, targets = batch

        # Use the same FP32 evaluation for both training-precision runs.
        with torch.autocast(device_type=inputs.device.type, enabled=False):
            logits = self(inputs).float()
            nll = torch.nn.functional.cross_entropy(
                logits.flatten(0, 1),
                targets.flatten(),
                reduction="sum",
            )

        self._val_nll += nll.detach().double()
        self._val_tokens += targets.numel()
        
    def on_validation_epoch_start(self):
        self._val_nll = torch.zeros((), dtype=torch.float64, device=self.device)
        self._val_tokens = 0

    def on_validation_epoch_end(self):
        if self.trainer.sanity_checking:
            return

        val_loss = self._val_nll / self._val_tokens
        self.log_dict(
            {
                "val_loss": val_loss,
                "val_perplexity": val_loss.exp(),
                "val_tokens": float(self._val_tokens),
                "val_at_update": float(self.logical_updates),
                "val_at_tokens": float(self.token_seen),
            },
            on_step=False,
            on_epoch=True,
        )
        
        generate_and_print_sample(
            self.model, self.tokenizer, self.device, self.start_context, context_length=self.context_length
        )

    # def configure_optimizers(self) : 
    #     return torch.optim.AdamW(
    #         self.parameters(),
    #         lr=self.config.training.lr_scheduler_kwargs.init_lr, 
    #         betas=tuple(self.config.training.optimizer_kwargs.betas),
    #         weight_decay=self.config.training.optimizer_kwargs.weight_decay,
    #     )


    # def configure_optimizers(self):  #nanochat
    #     weight_decay=self.config.training.optimizer_kwargs.weight_decay
    #     learning_rate=self.config.training.lr_scheduler_kwargs.init_lr
    #     betas=tuple(self.config.training.optimizer_kwargs.betas)
    #     # start with all of the candidate parameters
    #     param_dict = {pn: p for pn, p in self.named_parameters()}
    #     # filter out those that do not require grad
    #     param_dict = {pn: p for pn, p in param_dict.items() if p.requires_grad}
    #     # create optim groups. Any parameters that is 2D will be weight decayed, otherwise no.
    #     # i.e. all weight tensors in matmuls + embeddings decay, all biases and layernorms don't.

    #     decay_params = [p for n, p in param_dict.items() if p.dim() >= 2]
    #     nodecay_params = [p for n, p in param_dict.items() if p.dim() < 2]
    #     optim_groups = [
    #         {'params': decay_params, 'weight_decay': weight_decay},
    #         {'params': nodecay_params, 'weight_decay': 0.0}
    #     ]
    #     num_decay_params = sum(p.numel() for p in decay_params)
    #     num_nodecay_params = sum(p.numel() for p in nodecay_params)
    #     print(f"num decayed parameter tensors: {len(decay_params)}, with {num_decay_params:,} parameters")
    #     print(f"num non-decayed parameter tensors: {len(nodecay_params)}, with {num_nodecay_params:,} parameters")
    #     # Create AdamW optimizer and use the fused version if it is available
    #     fused_available = 'fused' in inspect.signature(torch.optim.AdamW).parameters
    #     use_fused = fused_available and self.device == 'cuda'
    #     extra_args = dict(fused=True) if use_fused else dict()
    #     optimizer = torch.optim.AdamW(optim_groups, lr=learning_rate, betas=betas, **extra_args)
    #     print(f"using fused AdamW: {use_fused}")

        # return optimizer
    def configure_optimizers(self) : 
        adamw_config=self.config.training.optimizer_kwargs.adamw
        muon_config=self.config.training.optimizer_kwargs.muon
        param_dict={ pn:p for pn,p in self.named_parameters()}
        param_dict={pn:p for pn,p in param_dict.items() if p.requires_grad}

        muons_params=[]
        adamw_params=[]

        for pn,p in param_dict.items() : 
            is_hidden_params=(
                p.ndim<=2 
                and "scale" not in pn 
                and "tok_emb" not in pn
                and "out_head" not in pn
            )
            if is_hidden_params : 
                muons_params.append(p)
            else : 
                adamw_params.append(p)
        optimizers_muon=Muon(
            muons_params, 
            lr=muon_config.lr, 
            weight_decay=muon_config.weight_decay,
            momentum=muon_config.momentum, 
            nesterov=muon_config.nesterov,
            ns_steps=muon_config.ns_steps, 
            compile_backend=True,

        )
        x0_params = [self.model.x0_scale]
        adamw_params = [p for p in adamw_params if p is not self.model.x0_scale]

        optimizers_adamw=torch.optim.AdamW(
            [
                {"params" : adamw_params} , {"params" : x0_params , "lr": 0.02}
            ],
            lr=adamw_config.lr, 
            betas=adamw_config.betas, 
            weight_decay=adamw_config.weight_decay, 
            fused=True
        )

        total_steps=self.config.training.lr_scheduler_kwargs.total_steps
        warmup_steps=self.config.training.lr_scheduler_kwargs.warmup_steps
        init_lr=self.config.training.lr_scheduler_kwargs.init_lr
        min_lr=self.config.training.lr_scheduler_kwargs.min_lr

        def lr_lambda(step) : 
            if step < warmup_steps:
                return step /max(1, warmup_steps)
            
            progress=(step - warmup_steps) / max(1, total_steps- warmup_steps)
            cosine=0.5*(1.0 +math.cos(math.pi*progress))
            min_ratio=min_lr/init_lr
            return min_ratio +(1.0-min_ratio)*cosine

        scheduler_adamw=torch.optim.lr_scheduler.LambdaLR(
            optimizers_adamw,
            lr_lambda,
        )
        scheduler_muon=torch.optim.lr_scheduler.LambdaLR(
            optimizers_muon, 
            lr_lambda,
        )
        return  [optimizers_adamw, optimizers_muon] , [scheduler_adamw, scheduler_muon]
        
    

    
# if __name__=="__main__" : 
#     config = load_config("./configs/training_config.yaml")
#     dm=QwenDataModule(
#         text_data_path=config.dataset.dataset_by_path, 
#         max_length=config.dataset.dataloader_kwargs.max_length, 
#         stride=config.dataset.dataloader_kwargs.stride,
#         batch_size=config.dataset.dataloader_kwargs.batch_size,
#         num_workers=config.dataset.dataloader_kwargs.num_workers,
#         seed=config.setting.seed
#     )
#     dm.setup("fit")
#     print("logger : ", len(dm.train_dataset))
#     print("logger : ", len(dm.val_dataset))
#     batch=next(iter(dm.train_dataloader()))

#     model=QwenModel(config)

#     inputs , target= batch
#     loss=calc_loss_batch(inputs, target, model.model, inputs.device)
#     print("logger : ", loss)

#     #next test 
#     trainder=L.Trainer(
#         fast_dev_run=1, 
#         accelerator="gpu",
#         devices=1, 
#         logger=True, 
#         enable_checkpointing=False, 


#     )
#     trainder.fit(model, datamodule=dm)

    
