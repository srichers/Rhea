'''
Author: Sherwood Richers

Copyright: GPLv3 (see LICENSE file)

This file contains the structure of the neural network, including the means of transforming between angular moments and the actual inputs/outputs of the ML model
'''

import torch
import numpy as np
from torch import nn
from ml_tools import ntotal
import e3nn.o3
import e3nn.nn
import box3d
from typing import List, Tuple

# irreps of the network input (per nu/nubar and flavor node); see NeuralNetwork.__init__
IRREPS_NETWORK_INPUT = "1x1o + 1x0e + 1x1o + 1x0e + 1x0e + 1x0e"

# generate the set of permutation equivariant inputs for each node
def PE_inputs(x):
        # compute the inputs to each node
        # subtract self to get the messages from neighbors orthogonal to the self node
        x_self = x
        x_flavor  = x.sum(dim=2, keepdim=True) - x_self
        x_nunubar = x.sum(dim=1, keepdim=True) - x_self
        x_all = x.sum(dim=(1,2), keepdim=True) - x_self - x_flavor - x_nunubar

        # normalize by the number of nodes contributing. Supposedly helps keep the scale of the activations reasonable.
        x_flavor  = x_flavor / (x.shape[2] - 1)
        x_nunubar = x_nunubar / (x.shape[1] - 1)
        x_all     = x_all / ((x.shape[1] - 1) * (x.shape[2] - 1))

        return x_self, x_flavor, x_nunubar, x_all

# Sorted concatenation of several tensors with the given irreps (strings or e3nn Irreps, one per
# tensor), e.g. the four permutation messages [x_self | x_flavor | x_nunubar | x_all], each with the
# block input's irreps: 4 x (2x0e+8x1o+2x2e) -> 8x0e+32x1o+8x2e. Blocks of the same irrep type are made
# adjacent (within a type they keep their input order), so a Linear on the sorted, simplified
# result needs one contraction per irrep type instead of one per (input block, output block) pair.
def _sorted_concat(irreps_list: List[e3nn.o3.Irreps]) -> Tuple[e3nn.o3.Irreps, List[Tuple[int, int, int]]]:
    blocks = []  # (irrep, input index, start, end) of every irrep block of every input
    for index, irreps in enumerate(irreps_list):
        start = 0
        for mul, ir in e3nn.o3.Irreps(irreps):
            if mul == 0:
                continue
            blocks.append((ir, index, start, start + mul * ir.dim))
            start += mul * ir.dim

    # sort the blocks by the irrep type
    blocks_sorted = sorted(blocks, key=lambda blk: blk[0])

    # for each block of the concatenation in order, (input index, start, end), the slice of that
    # input it comes from. _concat_slices(tensors, key) builds the concatenation with a single torch.cat
    # of views, so the features are copied once (cat + index_select would copy them twice).
    key = [(index, start, end) for _, index, start, end in blocks_sorted]

    # the sorted, simplified irreps of the concatenation
    irreps_sorted = e3nn.o3.Irreps([((end - start) // ir.dim, ir) for ir, _, start, end in blocks_sorted]).simplify()

    return irreps_sorted, key

# The reverse of a _sorted_concat key for one input: the (start, end) slices of the sorted
# concatenation that hold input `index`, in that input's own order. Concatenating them recovers it.
def _unsort_slices(key: List[Tuple[int, int, int]], index: int) -> List[Tuple[int, int]]:
    pieces = []  # (start in the input, start in the concatenation, end in the concatenation)
    offset = 0
    for j, start, end in key:
        if j == index:
            pieces.append((start, offset, offset + end - start))
        offset += end - start
    return [(a, b) for _, a, b in sorted(pieces)]

# builds the concatenation described by a _sorted_concat key from the tensors it was made for
def _concat_slices(parts: List[torch.Tensor], slices: List[Tuple[int, int, int]]):
    return torch.cat([parts[b][..., s:e] for b, s, e in slices], dim=-1)

# irreps of one set of features (z1 or z2) of a block to be mixed from the input irreps by Linear.
# A Linear can only map an irrep type to itself, so each block keeps only the
# types present in its own input.
def _mixed_message_irreps(irreps_in: e3nn.o3.Irreps, irreps_desired: e3nn.o3.Irreps) -> e3nn.o3.Irreps:
    # clean the inputs
    assert irreps_in == irreps_in.sort().irreps.simplify(), "irreps_in must be sorted and simplified"
    assert irreps_desired == irreps_desired.sort().irreps.simplify(), "irreps_desired must be sorted and simplified"
    assert irreps_desired.dim > 0, "Desired irreps cannot be empty"

    # keep only the irrep types present in the block input, and assert that at least one is shared
    available = {ir for _, ir in irreps_in}
    out = e3nn.o3.Irreps([(mul, ir) for mul, ir in irreps_desired if ir in available])
    assert out.dim > 0, f"mix irreps {irreps_desired} share no irrep type with the block input {irreps_in}"

    return out


# The permutation-equivariant tensor-product layer used by every block.
# The four permutation messages [x_self | x_flavor | x_nunubar | x_all] are concatenated (one block per
# irrep type, see _sorted_concat) and a single e3nn Linear maps them to two independent mixes z1, z2
# (mathematically the same as summing four message-wise Linears, but one kernel instead of four). One
# tensor product follows: TP(z1, NormActivation(z2)), where NormActivation is z/|z| * tanh(|z|)
# mix_irreps1 / mix_irreps2 set the irreps of z1 / z2 (see _mixed_message_irreps). Both are required: irreps
# strings or e3nn Irreps, sorted and simplified, used in every block.
class PETP(nn.Module):
    def __init__(self, irreps_in: e3nn.o3.Irreps, irreps_out: e3nn.o3.Irreps, mix_irreps1: e3nn.o3.Irreps, mix_irreps2: e3nn.o3.Irreps):
        super().__init__()
        irreps_in = e3nn.o3.Irreps(irreps_in)
        mix_irreps1 = e3nn.o3.Irreps(mix_irreps1)  # accepts irreps strings too
        mix_irreps2 = e3nn.o3.Irreps(mix_irreps2)

        # store the two mix specs as strings (which survive TorchScript) so reexport.py can rebuild the block
        self.mix_irreps1 = str(mix_irreps1)
        self.mix_irreps2 = str(mix_irreps2)

        # concatenate and sort the four permutation messages
        irreps_cat, self.cat_slices = _sorted_concat([irreps_in] * 4)  # the four permutation messages

        # build the irreps of the two mixed features z1 and z2, keeping only available irreps in irreps_in
        # (the first block's input, the raw moments, is not sorted, so sort it here)
        irreps_in_sorted = irreps_in.sort().irreps.simplify()
        irreps_z1 = _mixed_message_irreps(irreps_in_sorted, mix_irreps1)
        irreps_z2 = _mixed_message_irreps(irreps_in_sorted, mix_irreps2)

        # Build the irreps list to be output by Linear and the key allowing them to be unsorted into z1 and z2
        irreps_z, key = _sorted_concat([irreps_z1, irreps_z2])
        self.z1_slices = _unsort_slices(key, 0)
        self.z2_slices = _unsort_slices(key, 1)

        # define the three layers that do all the work.
        self.mix_pair = e3nn.o3.Linear(irreps_cat, irreps_z)
        self.norm_act = e3nn.nn.NormActivation(irreps_z2, torch.tanh, normalize=True)
        self.tp_mixed = e3nn.o3.FullyConnectedTensorProduct(irreps_z1, irreps_z2, irreps_out)

    # x has shape [nsamples, nunubar, flavor, features]
    def forward(self, x):
        # get the four permutation-equivariant messages
        x_self, x_flavor, x_nunubar, x_all = PE_inputs(x)

        # concatenate and sort the irreps from the four messages
        x_cat = _concat_slices([x_self, x_flavor, x_nunubar, x_all], self.cat_slices)

        # get the two mixed features z1, z2 as a linear combination of the irreps from the messages
        z = self.mix_pair(x_cat)
        z1 = torch.cat([z[..., a:b] for a, b in self.z1_slices], dim=-1)
        z2 = torch.cat([z[..., a:b] for a, b in self.z2_slices], dim=-1)

        # apply the tensor product of z1 and the normalized, activated z2
        return self.tp_mixed(z1, self.norm_act(z2))

class PE_ResidualGatedBlock(nn.Module):
    def __init__(self, irreps_in, irreps_out, act_scalars, act_gates, mix_irreps1, mix_irreps2, dropout_probability=0):
        super().__init__()
        # determine the irreps that need to go into gate
        irreps_scalars = irreps_out.filter(lambda mul_ir: mul_ir.ir.l == 0)
        irreps_nonscalars = irreps_out.filter(lambda mul_ir: mul_ir.ir.l > 0)

        # Gate always emits scalars before nonscalars internally regardless of what order
        # irreps_out was given in
        irreps_out = irreps_scalars + irreps_nonscalars
        self.irreps_out = irreps_out

        # Gate needs at least one nonscalar irrep to gate - its ElementwiseTensorProduct over
        # an empty pair fails. With none (e.g. growthrate's 1x0e output), there is nothing to
        # gate, so just activate the scalars directly instead.
        if len(irreps_nonscalars) > 0:
            irreps_gates = e3nn.o3.Irreps(f"{irreps_nonscalars.num_irreps}x0e")
            self.tp = PETP(irreps_in, irreps_scalars + irreps_gates + irreps_nonscalars, mix_irreps1, mix_irreps2)
            self.gate = e3nn.nn.Gate(
                irreps_scalars = irreps_scalars,
                act_scalars = [act_scalars] * len(irreps_scalars),
                irreps_gates = irreps_gates,
                act_gates = [act_gates] * len(irreps_gates),
                irreps_gated = irreps_nonscalars,
            )
        else:
            self.tp = PETP(irreps_in, irreps_scalars, mix_irreps1, mix_irreps2)
            self.gate = e3nn.nn.Activation(irreps_scalars, [act_scalars] * len(irreps_scalars))

        # e3nn's Dropout drops whole irreps rather than individual components, and its mask has
        # shape [sim, multiplicity], so it broadcasts over the nu/nubar and flavor axes. Both
        # rotational and flavor-permutation equivariance therefore survive it. torch.nn.Dropout
        # would break both - do not substitute it.
        self.dropout = e3nn.nn.Dropout(irreps_out, p=dropout_probability) if dropout_probability > 0 else nn.Identity()

        # When irreps_in != irreps_out there is no valid x + y to form, so this falls back to a
        # learned linear projection of x (a "projection shortcut", the standard ResNet answer to
        # a shape-changing residual block) instead of dropping the residual connection entirely.
        if irreps_in == irreps_out:
            self.skip = nn.Identity()
        else:
            self.skip = e3nn.o3.Linear(irreps_in, irreps_out)

        # ReZero (Bachlechner et al. 2020): a learnable per-block scale on the residual branch,
        # initialized to zero. Starting alpha at 0 makes every block equal to its skip path at
        # init regardless of depth, so training starts as if the stack had zero extra blocks and
        # each block's contribution grows only as its own alpha moves away from zero. alpha is a
        # single scalar multiplying y uniformly, so it commutes with rotation and flavor
        # permutation and does not disturb equivariance.
        self.alpha = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        # get the full output (scalars + gates + nonscalars) from one linear
        y = self.tp(x)

        # apply the gate.
        y = self.gate(y)

        # dropout goes on the residual branch only, so the skip path stays clean
        y = self.dropout(y)

        return self.skip(x) + self.alpha * y
    
# define the NN model
class NeuralNetwork(nn.Module):
    def __init__(self, parms):
        super().__init__()

        # initialize random seeds before layers are constructed/initialized.
        torch.manual_seed(parms["random_seed"])
        np.random.seed(parms["random_seed"])

        # The trunk and the two heads each have their own width.
        # scalars must come first in every branch, to stay consistent with the output of Gate
        for key in ["irreps_shared","irreps_F4","irreps_growthrate"]:
            assert parms[key] == parms[key].sort().irreps, key+" must have scalars first"

        # store input arguments
        self.NF = parms["NF"]

        # The input irreps for each node are just the 4 components of F4_in followed by 4 components of F4_box3d
        # the last two scalars are the sorted (min,max) pair of each flavor's two incident
        # Box3D pairwise growth rates - see predict_all
        self.irreps_in  = e3nn.o3.Irreps(IRREPS_NETWORK_INPUT)
        
        # one y matrix for ndens, one for flux
        # add one extra to predict growth rate
        self.average_heavies_in_final_state = parms["average_heavies_in_final_state"]
        self.conserve_lepton_number = parms["conserve_lepton_number"]

        # append a full layer including linear, activation, and dropout
        def append_full_layer(modules, in_irreps, out_irreps, dropout_probability):

            # every block uses PETP; the mixed-feature irreps are its only options
            for k in ("mix_irreps1", "mix_irreps2"):
                assert k in parms and str(parms[k]).strip() != "", \
                    f"parms['{k}'] must be set to an explicit irreps string (e.g. '2x0e+8x1o+2x2e'); there is no default"

            modules.append(PE_ResidualGatedBlock(
                in_irreps,
                out_irreps,
                parms["scalar_activation"   ],
                parms["nonscalar_activation"],
                parms["mix_irreps1"],
                parms["mix_irreps2"],
                dropout_probability
            ))


        # set up shared layers
        # nhidden_shared == 0 means no trunk at all: each head reads the input irreps directly,
        # and with single-layer heads the network has no hidden layer.
        def build_shared(modules_shared):
            assert(parms["nhidden_shared"] >= 0), "Number of shared hidden layers must not be negative"
            if parms["nhidden_shared"] == 0:
                return
            irreps_shared       = parms["irreps_shared"]
            dropout_probability = parms["dropout_shared"]
            append_full_layer(modules_shared, self.irreps_in, irreps_shared, dropout_probability)
            for _ in range(parms["nhidden_shared"]-1):
                append_full_layer(modules_shared, irreps_shared, irreps_shared, dropout_probability)
        irreps_trunk_out = parms["irreps_shared"] if parms["nhidden_shared"] > 0 else self.irreps_in

        # set up task-specific layers. nhidden_task is the exact number of layers: the first
        # layer's input is the trunk's output (irreps_shared, or irreps_in with no trunk) and the last layer's output is
        # always irreps_final (the task's output structure), regardless of nhidden_task - with
        # nhidden_task==1 those are the same layer, and irreps_task goes unused.
        def build_task(modules_task, nhidden_task, irreps_task, irreps_final, dropout_probability):
            assert nhidden_task >= 1, "Number of hidden layers must be positive"
            for i in range(nhidden_task):
                in_irreps  = irreps_trunk_out if i == 0 else irreps_task
                out_irreps = irreps_final if i == nhidden_task-1 else irreps_task
                append_full_layer(modules_task, in_irreps, out_irreps, dropout_probability)

        # put together the layers of the neural network
        modules_shared = []
        modules_growthrate = []
        modules_F4 = []
        build_shared(modules_shared)
        build_task(modules_growthrate, parms["nhidden_growthrate"], parms["irreps_growthrate"], e3nn.o3.Irreps("1x0e"       ), parms["dropout_growthrate"])
        build_task(modules_F4,         parms["nhidden_F4"],         parms["irreps_F4"        ], e3nn.o3.Irreps("1x0e + 1x1o"), parms["dropout_F4"        ])

        # turn the list of modules into a sequential model
        self.TP_activation_stack_shared     = nn.Sequential(*modules_shared)
        self.TP_activation_stack_growthrate = nn.Sequential(*modules_growthrate)
        self.TP_activation_stack_F4         = nn.Sequential(*modules_F4)

        # register lebedev quadrature tensors as buffers so they are scriptable and move with the model
        self.register_buffer('lebedev_pts', box3d.pts)
        self.register_buffer('lebedev_weights', box3d.weights)

        # print the model structure
        print(self)

    # convert the 3-flavor matrix into an effective 2-flavor matrix
    # input and output are indexed as [sim, nu/nubar, flavor, xyzt]
    # This assumes that the x flavors will represent the SUM of mu and tau flavors.
    @torch.jit.export
    def convert_y_to_2flavor(self, y):
        y2F = torch.zeros((y.shape[0],2,2,4), device=y.device)

        y2F[:,:,0,:] = y[:,:,0,:]
        y2F[:,:,1,:] = torch.sum(y[:,:,1:,:], dim=(2))

        return y2F

    # Push the inputs through the neural network
    # output is indexed as [sim, nu/nubar(out), flavor(out), nu/nubar(in), flavor(in)]
    def forward(self,x):

        # evaluate the shared portion of the network
        y_shared = self.TP_activation_stack_shared(x)

        # evaluate each task
        y_growthrate = self.TP_activation_stack_growthrate(y_shared)
        y_F4         = self.TP_activation_stack_F4(y_shared)

        #assert torch.all(torch.isfinite(y_stability))
        #assert torch.all(torch.isfinite(y_growthrate))
        #assert torch.all(torch.isfinite(y_F4))

        return y_F4, y_growthrate

    # X is just F4_initial [nsamples, 2, NF, xyzt]
    # use_network=False returns the analytic box3d result with no learned correction
    # (the type hint is required by torch.jit.script, which otherwise assumes Tensor)
    @torch.jit.export
    def predict_all(self, F4_in, use_network: bool = True):

        # get the total density
        nsims = F4_in.shape[0]
        F4_in = F4_in.view((nsims,2,self.NF,4))
        ntot = ntotal(F4_in) # [nsims]

        # normalize the inputs by the total density
        F4_in = F4_in / ntot[:,None,None,None]

        # Box3D is a helper baseline, not a constraint on the actual model input. For
        # superluminal beam inputs, cap only the proxy passed to Box3D; keep F4_in intact
        # for the network and as the base state to which its residual is added.
        F4_box3d = box3d.cap_flux_factor(F4_in)
        dF4_box3d, pairwise_growthrate_box3d = box3d.mixBox3D_lebedev(F4_box3d, self.lebedev_pts, self.lebedev_weights)

        # the fastest growing pair sets the growth rate. Every pair is tested, so a crossing
        # between the heavies is seen. This is invariant under any permutation of the flavors.
        rate01 = pairwise_growthrate_box3d[:,0]
        rate02 = pairwise_growthrate_box3d[:,1]
        rate12 = pairwise_growthrate_box3d[:,2]
        growthrate_box3d = torch.maximum(rate01, torch.maximum(rate02, rate12))

        if use_network:
            # Give each flavor its two incident pairwise growth rates as an extra pair of
            # scalar input channels, sorted (min,max)
            incident_min = torch.stack([torch.minimum(rate01,rate02),
                                         torch.minimum(rate01,rate12),
                                         torch.minimum(rate02,rate12)], dim=1) # [nsims,NF]
            incident_max = torch.stack([torch.maximum(rate01,rate02),
                                         torch.maximum(rate01,rate12),
                                         torch.maximum(rate02,rate12)], dim=1) # [nsims,NF]

            # broadcast identically across nu/nubar - the pairwise rate is a property of a
            # flavor pair, not of nu vs nubar - and give each a trailing xyzt-like axis of 1
            incident_min = incident_min[:,None,:,None].expand(-1,2,-1,-1) # [nsims,2,NF,1]
            incident_max = incident_max[:,None,:,None].expand(-1,2,-1,-1) # [nsims,2,NF,1]

            # Combine F4_in, the Box3D change, and the sorted incident growth rates into a
            # joint input of shape [nsamples, nu/nubar, flavor, features]
            F4_joint = torch.cat([F4_in, dF4_box3d, incident_min, incident_max], dim=-1)

            # propagate through the network
            y_F4, y_growthrate = self.forward(F4_joint)

            # pool over features to get permutation-invariant output
            # Averaging over nodes in the graph
            y_growthrate = torch.mean(y_growthrate, dim=(1,2))

            # Box3D and the network both supply a correction to the input
            # reshape Gate's output to match conventions of the data passed in
            # (i.e., vector then scalar)
            y_F4       = y_F4.reshape((nsims,2,self.NF,4))
            y_F4       = torch.cat([y_F4[:,:,:,1:], y_F4[:,:,:,0:1]], dim=-1)
            F4_out     = F4_in + dF4_box3d + y_F4
            # the network corrects Box3D's growth rate by a factor: y=0 reproduces Box3D exactly, the
            # prediction stays positive wherever Box3D's is, and is exactly zero where Box3D finds no
            # crossing, matching the analytic stability flag
            growthrate = growthrate_box3d * torch.exp(torch.squeeze(y_growthrate))
        else:
            # clone because the conservation enforcement below is in-place
            F4_out     = (F4_in + dF4_box3d).clone()
            growthrate = growthrate_box3d

        # enforce symmetry in the heavies
        if self.average_heavies_in_final_state:
            F4_out[:,:,1:,:] = F4_out.clone().detach()[:,:,1:,:].mean(dim=2, keepdim=True)

        # ensure the flavor-traced number is conserved
        F4_in = F4_in.view((nsims,2,self.NF,4))
        F4_in_flavortrace = torch.sum(F4_in, dim=2, keepdim=True)
        F4_out_flavortrace = torch.sum(F4_out, dim=2, keepdim=True)
        F4_out_excess = F4_out_flavortrace - F4_in_flavortrace
        F4_out[:,:,:,:] -= F4_out_excess / self.NF

        # ensure that ELN is conserved
        # xyzt index 3 is the number density. Correcting a flux component
        # instead would not be rotationally equivariant.
        if self.conserve_lepton_number:
            ELN_in  = F4_in[:,0,:,3]  - F4_in[:,1,:,3]
            ELN_out = F4_out[:,0,:,3] - F4_out[:,1,:,3]
            ELN_excess = ELN_out - ELN_in
            F4_out[:,0,:,3] -= ELN_excess / 2.0
            F4_out[:,1,:,3] += ELN_excess / 2.0

        # rescale F4_out to the original total density
        F4_out = F4_out * ntot[:,None,None,None]

        # return growthrate in the same units (number density)
        # Multiplying by sqrt(2) G_F not done here because it causes issues with single-precision floats
        growthrate = growthrate * ntot

        #assert torch.all(torch.isfinite(F4_out))
        #assert torch.all(torch.isfinite(growthrate))
        #assert torch.all(torch.isfinite(stability))

        # stability is determined only by box3d, output as float. nan if box3d refused.
        stability = torch.where(torch.isnan(growthrate_box3d),
                                torch.full_like(growthrate_box3d, float("nan")),
                                (growthrate_box3d <= 0).float())

        return F4_out, growthrate, stability
