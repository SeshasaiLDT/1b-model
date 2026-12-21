import math
from torch.optim.lr_scheduler import LambdaLR

def cosine(optimizer,peak,minimum,warmup,total):
    def ratio(step):
        if step<warmup: return (step+1)/max(1,warmup)
        fraction=min(1,(step-warmup)/max(1,total-warmup))
        return minimum/peak+(1-minimum/peak)*(1+math.cos(math.pi*fraction))/2
    return LambdaLR(optimizer,ratio)
