from __future__ import annotations

from dataclasses import dataclass

try:
    import torch
    from torch import nn
except ImportError as exc:  # pragma: no cover - exercised only when dependency is absent.
    raise RuntimeError("PyTorch is required for HMSLSTM training. Install torch first.") from exc


@dataclass
class HMSLSTMState:
    c: torch.Tensor
    h: torch.Tensor
    z: torch.Tensor

class StraightThroughRound(torch.autograd.Function):
    @staticmethod
    def forward(ctx, value):
        return torch.round(value)

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output


class HMSLSTMCell(nn.Module):
    def __init__(self, hstate_size: int, h_below_size: int, h_above_size: int, dropout_p: float = 0.0) -> None:
        super().__init__()
        self.hstate_size = hstate_size
        self.h_below_size = h_below_size
        self.h_above_size = h_above_size
        self.linear = nn.Linear(hstate_size + h_below_size + h_above_size, 4 * hstate_size + 1)
        self.dropout = nn.Dropout(dropout_p)

    def zero_state(self, batch_size: int, device: torch.device, dtype: torch.dtype) -> HMSLSTMState:
        return HMSLSTMState(
            c=torch.zeros(batch_size, self.hstate_size, device=device, dtype=dtype),
            h=torch.zeros(batch_size, self.hstate_size, device=device, dtype=dtype),
            z=torch.zeros(batch_size, 1, device=device, dtype=dtype),
        )

    def forward(self, h_above: torch.Tensor, h_below: torch.Tensor, z_below: torch.Tensor, state: HMSLSTMState):
        s_rec = state.h
        s_td = state.z * h_above
        s_bu = z_below * h_below
        concat = self.linear(torch.cat([s_rec, s_td, s_bu], dim=1))
        pre_f, pre_i, pre_o, pre_g, pre_z_next = torch.split(
            concat,
            [self.hstate_size, self.hstate_size, self.hstate_size, self.hstate_size, 1],
            dim=1,
        )
        input_gate = torch.sigmoid(pre_i)
        update_gate = torch.tanh(pre_g)
        forget_gate = torch.sigmoid(pre_f)
        output_gate = torch.sigmoid(pre_o)

        z = state.z
        flush_c = input_gate * update_gate
        update_c = state.c * forget_gate + input_gate * update_gate
        c_next = torch.where(z.eq(1.0), flush_c, torch.where(z_below.eq(1.0), update_c, state.c))

        proposed_h = output_gate * torch.tanh(c_next)
        h_next = torch.where(z.eq(1.0), proposed_h, torch.where(z_below.eq(1.0), proposed_h, state.h))
        z_next = StraightThroughRound.apply(torch.sigmoid(pre_z_next))
        h_next = self.dropout(h_next)
        return torch.cat([h_next, z_next], dim=1), HMSLSTMState(c=c_next, h=h_next, z=z_next), concat


class MultiHMSLSTM(nn.Module):
    def __init__(self, cells: list[HMSLSTMCell]) -> None:
        super().__init__()
        self.cells = nn.ModuleList(cells)

    def zero_state(self, batch_size: int, device: torch.device, dtype: torch.dtype) -> list[HMSLSTMState]:
        return [cell.zero_state(batch_size, device, dtype) for cell in self.cells]

    def forward_step(self, raw_inputs: torch.Tensor, states: list[HMSLSTMState]):
        next_states: list[HMSLSTMState] = []
        outputs: list[torch.Tensor] = []
        h_aboves = [state.h for state in states[1:]]
        h_aboves.append(raw_inputs.new_zeros(raw_inputs.shape[0], self.cells[-1].h_above_size))
        current = raw_inputs
        concat = None
        for index, cell in enumerate(self.cells):
            h_below = current[:, : cell.h_below_size]
            z_below = current[:, cell.h_below_size : cell.h_below_size + 1]
            output, state, concat = cell(h_aboves[index], h_below, z_below, states[index])
            outputs.append(output[:, : cell.hstate_size])
            next_states.append(state)
            current = output
        return outputs, next_states, concat


class HMSLSTMBlock(nn.Module):
    def __init__(self, input_size: int, hstate_size: list[int], num_layers: int, dropout_p: float = 0.0) -> None:
        super().__init__()
        if num_layers != len(hstate_size):
            raise ValueError("num_layers must match len(hstate_size)")
        cells: list[HMSLSTMCell] = []
        for layer in range(num_layers):
            if layer == 0:
                h_below_size = input_size
                h_above_size = hstate_size[layer + 1] if num_layers > 1 else hstate_size[0]
            elif layer == num_layers - 1:
                h_below_size = hstate_size[layer - 1]
                h_above_size = hstate_size[0]
            else:
                h_below_size = hstate_size[layer - 1]
                h_above_size = hstate_size[layer + 1]
            cells.append(HMSLSTMCell(hstate_size[layer], h_below_size, h_above_size, dropout_p=dropout_p))
        self.multi_cell = MultiHMSLSTM(cells)
        self.num_layers = num_layers

    def forward(self, inputs: torch.Tensor):
        batch_size, step_size, _ = inputs.shape
        states = self.multi_cell.zero_state(batch_size, inputs.device, inputs.dtype)
        z_ones = torch.ones(batch_size, 1, device=inputs.device, dtype=inputs.dtype)
        layer_outputs = [[] for _ in range(self.num_layers)]
        concats = []
        for time_step in range(step_size):
            raw_input = torch.cat([inputs[:, time_step, :], z_ones], dim=1)
            outputs, states, concat = self.multi_cell.forward_step(raw_input, states)
            for layer, output in enumerate(outputs):
                layer_outputs[layer].append(output)
            concats.append(concat)
        stacked = [torch.stack(outputs, dim=0) for outputs in layer_outputs]
        return stacked, states, torch.stack(concats, dim=0)


class HMSLSTMRegressor(nn.Module):
    def __init__(
        self,
        feature_size: int = 4,
        step_size: int = 30,
        pre_fc1_size: int = 32,
        post_fc1_size_per_layer: int = 16,
        embb_size: int = 16,
        embb_size2: int = 16,
        post_fc2_size: int = 8,
        hstate_size: list[int] | None = None,
        num_layers: int = 4,
        dropout_p: float = 0.0,
    ) -> None:
        super().__init__()
        self.step_size = step_size
        self.hstate_size = hstate_size or [32, 32, 32, 32]
        self.num_layers = num_layers
        self.pre_fc1 = nn.Sequential(nn.Linear(feature_size, pre_fc1_size), nn.BatchNorm1d(pre_fc1_size), nn.ReLU(), nn.Dropout(dropout_p))
        self.hmslstm = HMSLSTMBlock(pre_fc1_size, self.hstate_size, num_layers, dropout_p=dropout_p)
        self.post_fc1_layers = nn.ModuleList(
            [nn.Sequential(nn.Linear(self.hstate_size[layer], post_fc1_size_per_layer), nn.BatchNorm1d(post_fc1_size_per_layer)) for layer in range(num_layers)]
        )
        self.post_fc1_activation = nn.Sequential(nn.ReLU(), nn.Dropout(dropout_p))
        self.embeddings = nn.Sequential(nn.Linear(post_fc1_size_per_layer * num_layers, embb_size), nn.BatchNorm1d(embb_size), nn.ReLU(), nn.Dropout(dropout_p))
        self.embeddings2 = nn.Sequential(nn.Linear(embb_size, embb_size2), nn.BatchNorm1d(embb_size2), nn.ReLU(), nn.Dropout(dropout_p))
        self.post_fc2 = nn.Sequential(nn.Linear(embb_size2, post_fc2_size), nn.BatchNorm1d(post_fc2_size), nn.ReLU(), nn.Dropout(dropout_p))
        self.last_fc = nn.Linear(post_fc2_size, 1)

    def forward(self, inputs: torch.Tensor):
        batch_size, step_size, feature_size = inputs.shape
        pre = self.pre_fc1(inputs.reshape(-1, feature_size)).reshape(batch_size, step_size, -1)
        mid_layers, states, concat = self.hmslstm(pre)
        post_parts = []
        for layer, outputs in enumerate(mid_layers):
            last_output = outputs[-1]
            post_parts.append(self.post_fc1_layers[layer](last_output))
        post_fc1 = self.post_fc1_activation(torch.cat(post_parts, dim=1))
        embeddings = self.embeddings(post_fc1)
        embeddings2 = self.embeddings2(embeddings)
        post_fc2 = self.post_fc2(embeddings2)
        raw = self.last_fc(post_fc2)
        output = 10.0 * torch.sigmoid(raw)
        return output, {
            "pre_fc1": pre,
            "mid_layers": mid_layers,
            "post_fc1": post_fc1,
            "embeddings": embeddings,
            "embeddings2": embeddings2,
            "post_fc2": post_fc2,
            "before_last_sigmoid": raw,
            "states": states,
            "concat": concat,
        }
