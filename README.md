This folder contains python files that are used to gather the explanations for Actor Critic with experience replay based treatment planners.

====================Environment Setup===================================
Run the following commmand for environment setup:

conda env create -f environment.yml

To get the explainable AI based results, run IntegratedGradientActorCritic.py

To plot IG based contribution colormap to the DVH, run PlottingIGColormap.py

To get the entropy among the policy of the agents, run EntropyComparison.py

To get the TPP Space distribution of the final TPP space, run FinalTPPSpaceDistribution.py

To get the ideal Steps needed for each agent, run IdealStepComparison.py

To get weighted similarity comparison between the policy and the reward, run SimilarityComparison.py

To get the long and short term memory of the cases where IG contribution from the DVH favoured action 1 or action 11, run SeparatingIGforAction1and11.py

To plot the histogram of those cases, run PlottingHistogramForAction1and11.py

To create a t-SNE map of all the long and short term memories for different simplified sequential inputs, run CreateTSNEMapsLSTM.py








