import torch
import deepspeed
import argparse
from model import SimpleClassifier
from data_loader import get_data_loaders
from tqdm import tqdm
import numpy as np

def add_argument():
    parser = argparse.ArgumentParser(description='DeepSpeed Training')
    parser.add_argument('--local_rank', type=int, default=-1,
                        help='local rank passed from distributed launcher')
    parser.add_argument('--epochs', type=int, default=10,
                        help='number of epochs to train')
    parser = deepspeed.add_config_arguments(parser)
    return parser

def train(model, train_loader, epoch, engine):
    model.train()
    total_loss = 0
    correct = 0
    total = 0
    
    pbar = tqdm(train_loader, desc=f'Epoch {epoch}')
    for batch_idx, (data, target) in enumerate(pbar):
        data = data.to(engine.device)
        target = target.to(engine.device)
        
        # 前向传播
        output = model(data)
        loss = torch.nn.functional.cross_entropy(output, target)
        
        # 反向传播
        engine.backward(loss)
        engine.step()
        
        # 统计
        total_loss += loss.item()
        _, predicted = output.max(1)
        total += target.size(0)
        correct += predicted.eq(target).sum().item()
        
        # 更新进度条
        pbar.set_postfix({
            'Loss': f'{total_loss/(batch_idx+1):.4f}',
            'Acc': f'{100.*correct/total:.2f}%'
        })
    
    return total_loss / len(train_loader), 100. * correct / total

def test(model, test_loader, engine):
    model.eval()
    test_loss = 0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for data, target in tqdm(test_loader, desc='Testing'):
            data = data.to(engine.device)
            target = target.to(engine.device)
            
            output = model(data)
            test_loss += torch.nn.functional.cross_entropy(output, target).item()
            _, predicted = output.max(1)
            total += target.size(0)
            correct += predicted.eq(target).sum().item()
    
    test_loss /= len(test_loader)
    accuracy = 100. * correct / total
    
    print(f'Test set: Average loss: {test_loss:.4f}, '
          f'Accuracy: {correct}/{total} ({accuracy:.2f}%)')
    
    return test_loss, accuracy

def main():
    parser = add_argument()
    args = parser.parse_args()
    
    # 初始化DeepSpeed
    model = SimpleClassifier(input_dim=784, hidden_dim=128, num_classes=10)
    
    # 获取数据加载器
    train_loader, test_loader = get_data_loaders(batch_size=64)
    
    # 初始化DeepSpeed引擎
    model_engine, optimizer, train_loader, lr_scheduler = deepspeed.initialize(
        args=args,
        model=model,
        model_parameters=model.parameters(),
        training_data=train_loader.dataset
    )
    
    print(f"Using DeepSpeed with {torch.cuda.device_count()} GPUs")
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # 训练循环
    best_accuracy = 0
    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = train(model_engine, train_loader, epoch, model_engine)
        test_loss, test_acc = test(model_engine, test_loader, model_engine)
        
        if test_acc > best_accuracy:
            best_accuracy = test_acc
            # 保存最佳模型
            if model_engine.local_rank == 0:
                torch.save(model_engine.module.state_dict(), 'best_model.pth')
                print(f'New best model saved with accuracy: {best_accuracy:.2f}%')
        
        print(f'Epoch {epoch}: Train Loss: {train_loss:.4f}, '
              f'Train Acc: {train_acc:.2f}%, Test Acc: {test_acc:.2f}%')
    
    print(f'Training completed! Best accuracy: {best_accuracy:.2f}%')

if __name__ == '__main__':
    main()