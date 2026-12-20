import torch


class SpikeFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input, alpha=4.0):
        ctx.save_for_backward(input)
        ctx.alpha = alpha
        return (input > 0).float()

    @staticmethod
    def backward(ctx, grad_output):
        (input_,) = ctx.saved_tensors
        alpha = ctx.alpha
        grad_input = grad_output * alpha * torch.sigmoid(alpha * input_) * (1 - torch.sigmoid(alpha * input_))
        return grad_input, None


class SuperSpike(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input, beta=10.0):
        ctx.save_for_backward(input)
        ctx.beta = beta
        return (input > 0).float()

    @staticmethod
    def backward(ctx, grad_output):
        (input_,) = ctx.saved_tensors
        beta = ctx.beta
        grad_input = grad_output / (beta * torch.abs(input_) + 1.0) ** 2
        return grad_input, None


spike_fn = SpikeFunction.apply
superspike_fn = SuperSpike.apply
