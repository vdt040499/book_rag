import torch

print(f'CUDA Available: {torch.cuda.is_available()}')
print(f'Device Count: {torch.cuda.device_count()}')
if torch.cuda.is_available():
    print(f'Current Device: {torch.cuda.current_device()}')
    print(f'Device Name: {torch.cuda.get_device_name(0)}')
    print(f'CUDA Version: {torch.version.cuda}')
    
    # Test GPU memory
    x = torch.randn(1000, 1000, device='cuda')
    print(f'Test tensor device: {x.device}')
    print(f'GPU memory allocated: {torch.cuda.memory_allocated() / 1024**3:.2f} GB')
else:
    print('CUDA not available')
