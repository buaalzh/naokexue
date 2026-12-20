import torch


class _SigmoidSpike(torch.autograd.Function):
    @staticmethod
    def forward(ctx, voltage, beta):
        ctx.save_for_backward(voltage)
        ctx.beta = beta
        return (voltage > 0).to(voltage.dtype)

    @staticmethod
    def backward(ctx, grad):
        (voltage,) = ctx.saved_tensors
        probability = torch.sigmoid(ctx.beta * voltage)
        return grad * ctx.beta * probability * (1 - probability), None


class _SuperSpike(torch.autograd.Function):
    @staticmethod
    def forward(ctx, voltage, beta, gamma):
        ctx.save_for_backward(voltage)
        ctx.beta, ctx.gamma = beta, gamma
        return (voltage > 0).to(voltage.dtype)

    @staticmethod
    def backward(ctx, grad):
        (voltage,) = ctx.saved_tensors
        return grad * ctx.gamma / (1 + ctx.beta * voltage.abs()).square(), None, None


def sigmoid_spike(voltage, beta=4.0):
    return _SigmoidSpike.apply(voltage, beta)


def superspike(voltage, beta=10.0, gamma=1.0):
    return _SuperSpike.apply(voltage, beta, gamma)
