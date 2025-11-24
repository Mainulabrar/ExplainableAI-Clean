import torch
import sys
import os
import re
import numpy as np
from torch import nn
from torch.nn import functional as F
from gym.spaces import Discrete
import shap
from captum.attr import IntegratedGradients


class ActorCritic(nn.Module):
  def __init__(self, observation_space, action_space, hidden_size):
    super(ActorCritic, self).__init__()
    self.state_size = 300
    self.action_size = action_space.n


    self.fc1 = nn.Linear(self.state_size, hidden_size) # (2,32)
    self.lstm = nn.LSTMCell(hidden_size, hidden_size) # (32,32)
    self.fc_actor = nn.Linear(hidden_size, self.action_size) # (32, 4)
    self.fc_critic = nn.Linear(hidden_size, self.action_size) # (32,4)

  def forward(self, x, hx, cx):

    x = F.relu(self.fc1(x))
    h = self.lstm(x, (hx,cx))  # h is (hidden state, cell state)
    x = h[0]
    policy = F.softmax(self.fc_actor(x), dim=1).clamp(max=1 - 1e-20)  # Prevent 1s and hence NaNs
    Q = self.fc_critic(x)
    V = (Q * policy).sum(1, keepdim=True)  # V is expectation of Q under π
    return policy

def state_to_tensor(state):
  return torch.from_numpy(state).float().unsqueeze(0)



baseline = np.zeros(300)
baselineSharp = baseline.copy()
baselineSharp[0] = 95.0
baselineSharp[1] = 0.5
baselineSharp[2] = 0.05


baselineTensor = state_to_tensor(baseline)
print('baselineTensor', baselineTensor)


test_set = [ '008', '009', '010', '013', '014', '015', '016', '017', '018', '020', '022', '023', '025', '026', '027', '028', '030', '031', '036', '037', '039', '043', '045', '046', '054', '057', '061', '065', '066', '068', '070', '073', '074', '077', '080', '081', '083', '084', '085', '087', '088', '091', '092', '093', '095', '097', '098']

# NetSet = ['99999','120499', '139999' ,'159999', '179999' , '199999']
NetSet = ['120499', '139999' ,'159999', '179999' , '199999']


for net in NetSet:
    model = ActorCritic(np.zeros([300]), Discrete(18), 32)
    model.load_state_dict(torch.load(f'/home/mainul/Actor-critic-based-treatment-planning/acer_VTPN-12-18-23/results/results/episode{net}.pth'))
    model.eval()
    for patient in test_set:

        directory = f"/data2/mainul/explainableAIResultsMultiplePatientCases/AllTrainingStepsThemSelves1/PaperInitLSTM{net}"

        Y = np.load(directory+f"/dataWithPlanscoreRun/{patient}tpptuning120499.npz")

        repSize = Y['l1'].nonzero()[0].size

        hx0 = torch.zeros(1, 32)
        cx0 = torch.zeros(1, 32)
        hx = hx0.clone()
        cx = cx0.clone()
        h = (hx, cx)
        output = model(baselineTensor, hx, cx)
        np.savetxt(directory+"/backgroundForIGLSTM.txt", output.detach().numpy())

        for i in range(repSize-1):
            print('Net', net)
            print('StepNumber', repSize)
            print('patient', patient)
            print('i', i)
            state = state_to_tensor(np.load(directory+f"/dataWithPlanscoreRun/{patient}xDVHY120499step{i}.npy"))
            if i != 0:
               hx = torch.tensor(np.load(directory+f"/dataWithPlanscoreRun/{patient}hx120499step{i-1}.npy"))
               cx = torch.tensor(np.load(directory+f"/dataWithPlanscoreRun/{patient}cx120499step{i-1}.npy"))
            print(state.shape)
            ig = IntegratedGradients(model)
            Policy = np.load(directory+f"/dataWithPlanscoreRun/{patient}Policy120499step{i}.npy")
            print('savedPolicy', Policy)
            PolicySort = np.sort(Policy, axis = 1)[:, ::-1]
            actionPolicy = np.argwhere(Policy == PolicySort[0,0])[0,1].item()
            actionPolicy2nd = np.argwhere(Policy == PolicySort[0,1])[0,1].item()

            print('actionPolicy', actionPolicy)

            for j in range(18):
              attributions, delta = ig.attribute(inputs = (state, hx, cx), baselines= (baselineTensor,hx0, cx0), target = j, return_convergence_delta=True)

              print(f'IG Values For state 0: step{i}', attributions)
              TotalAttributions = np.sum(attributions[0].numpy())+np.sum(attributions[1].numpy())+np.sum(attributions[2].numpy())
              print(f'Total  IG Values For state 0: step{i}', TotalAttributions)
              prediction = output.detach().numpy()[0, j]+ TotalAttributions
       
              print('adding Up baseline and summed all the feature contributions of IG values', prediction)
              
              prediction = output.detach().numpy()[0, j]+ TotalAttributions

              print('Mannually Calculated delta', -model(state, hx, cx).detach().numpy()[0, j] + prediction)
              print('Mannually Calculated delta from saved Policy', -Policy[0, j] + prediction)         

              np.savetxt(directory+f"/{patient}attributionStateRep{i}action{j}.txt", attributions[0].numpy())
              np.savetxt(directory+f"/{patient}attributionhxRep{i}action{j}.txt", attributions[1].numpy())
              np.savetxt(directory+f"/{patient}attributioncxRep{i}action{j}.txt", attributions[2].numpy())

              print("Convergence Delta:", delta)




