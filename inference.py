import torch

from data.dataset import create_dataloader
from model.config_loader import get_model_config, load_config
from model.tokenizer import Qwen3Tokenizer
from model.Qwen3 import Qwen3Model
from model.utils import train_model_simple
from model.tokenizer import load_tokenizer


if  __name__=="__main__" : 
    config = load_config()
    file_path = config.dataset.dataset_by_path
    with open(file_path, 'r', encoding="utf-8") as f :
        text_data=f.read()

    train_ration=0.9
    split_idx=int(train_ration*len(text_data))
    train_data=text_data[:split_idx]
    val_data=text_data[split_idx:]



    # import the tokenizer 
    torch.manual_seed(123)
    print("logger : Run inference")
    tokenizer=load_tokenizer(config)
    config_model = get_model_config(config)
    model = Qwen3Model(config_model)

    device="cuda" if torch.cuda.is_available() else "cpu"

    train_loader=create_dataloader(train_data, batch_size=2, max_length=config_model['context_length'], stride=config_model["context_length"],tokenizer = load_tokenizer(config), drop_last=True, shuffle=True, num_workers=0)
    val_loader=create_dataloader(val_data,batch_size=2, max_length=config_model['context_length'] , stride=config_model['context_length'],tokenizer = load_tokenizer(config), drop_last=False, shuffle=False, num_workers=0)


    # print("train loader: ")
    # for x,y in train_loader : 
    #     print(x.shape, y.shape)


    # print("val loader")
    # for x, y, in val_loader : 
    #     print(x.shape, y.shape)

    model.to(device)
    # with torch.no_grad(): 
    #     train_loss=calc_loss_loader(train_loader, model , device)
    #     val_loss=calc_loss_loader(val_loader, model, device)

    # print('logger trainning loss: ', train_loss)
    # print("logger validation loss: ", val_loss)

    optimizer=torch.optim.AdamW(
        model.parameters(), 
        lr=0.0004, weight_decay=0.1
        )
    num_epochs=10
    train_losses , val_losses, tokens_seen=train_model_simple(
        model, train_loader, val_loader, optimizer, device, 
        num_epochs=num_epochs, eval_freq=5, eval_iter=5, 
        start_context="What is his name?", tokenizer=tokenizer, context_length=config_model["context_length"]
    )
