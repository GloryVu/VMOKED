import cv2
import numpy as np
import torch
from torchprofile import profile_macs

# Constants from the original code
bbox_motion_resize_w = 75
bbox_motion_resize_h = 75

def similarity(img1, img2):
    if(img1.shape != img2.shape):
        img1 = cv2.resize(img1, [img2.shape[1], img2.shape[0]])
    gray1 = cv2.cvtColor(img1, cv2.COLOR_RGB2GRAY)
    gray2 = cv2.cvtColor(img2, cv2.COLOR_RGB2GRAY)
    diff = cv2.absdiff(gray1, gray2)
    similarity = 1 - diff.sum() / float(img1.shape[0]*img1.shape[1]*255)
    return similarity

def motion_measure(input_motion):
    sim = 0
    origin_h, orgin_w, _ = input_motion[0].shape
    input_motion = [cv2.resize(im, (bbox_motion_resize_h, bbox_motion_resize_w))
                    for im in input_motion]
    for i in range(len(input_motion)-1):
        sim += similarity(input_motion[i], input_motion[i+1])
    return (1-sim/(len(input_motion)-1))*(bbox_motion_resize_h*bbox_motion_resize_w)/(origin_h*orgin_w)

class MotionMeasureWrapper(torch.nn.Module):
    def __init__(self):
        super().__init__()
        
    def forward(self, x):
        # Convert torch tensor to numpy array
        x_np = x.cpu().numpy()
        # Convert from NCHW to NHWC
        x_np = np.transpose(x_np, (0, 2, 3, 1))
        # Convert to uint8
        x_np = (x_np * 255).astype(np.uint8)
        # Process each batch
        results = []
        for batch in x_np:
            result = motion_measure(batch)
            results.append(result)
        return torch.tensor(results, device=x.device)

def measure_motion_flops(sequence_length=8, batch_size=1):
    # Create random input tensor (batch_size, sequence_length, channels, height, width)
    input_tensor = torch.randn(batch_size, sequence_length, 3, 224, 224)
    
    # Create wrapper model
    model = MotionMeasureWrapper()
    
    # Measure FLOPS
    flops = profile_macs(model, input_tensor)
    
    print(f"Input shape: {input_tensor.shape}")
    print(f"FLOPS: {flops}")
    print(f"GFLOPs: {flops/1e9:.6f}")
    
    return flops

if __name__ == "__main__":
    # Test with different sequence lengths
    sequence_lengths = [4, 8, 16, 32]
    for seq_len in sequence_lengths:
        print(f"\nTesting with sequence length: {seq_len}")
        measure_motion_flops(sequence_length=seq_len) 