import numpy as np
import matplotlib.pyplot as plt
import os


test_set = ['015', '023', '073', '098']

NetSet = ['79999', '99999', '119999', '139999', '159999', '179999', '199999', '219999', '223999']


for net in NetSet:

	for patient in test_set:
	    StepNumIndicator = np.load(f"/data2/mainul/explainableAIResultsMultiplePatientCases/AllTrainingStepsThemSelves/PaperInitLSTM{net}/dataWithPlanscoreRun/{patient}tpptuning120499.npz")
	    repSize = StepNumIndicator['l1'].nonzero()[0].size


	    for i in range(repSize-1):
		    Y = np.load(f"/data2/mainul/explainableAIResultsMultiplePatientCases/AllTrainingStepsThemSelves/PaperInitLSTM{net}/dataWithPlanscoreRun/{patient}xDVHY120499step{i}.npy")

		    actionPolicy = np.argmax(np.load(f'/data2/mainul/explainableAIResultsMultiplePatientCases/AllTrainingStepsThemSelves/PaperInitLSTM{net}/dataWithPlanscoreRun/{patient}Policy120499step{i}.npy'))
		    actionPolicyPolicyvalue = np.max(np.load(f'/data2/mainul/explainableAIResultsMultiplePatientCases/AllTrainingStepsThemSelves/PaperInitLSTM{net}/dataWithPlanscoreRun/{patient}Policy120499step{i}.npy'))
		    Policy = np.load(f"/data2/mainul/explainableAIResultsMultiplePatientCases/AllTrainingStepsThemSelves/PaperInitLSTM{net}/dataWithPlanscoreRun/{patient}Policy120499step{i}.npy")
		    PolicySort = np.sort(Policy, axis = 1)[:, ::-1]
	        
		    actionPolicy2nd = np.argwhere(Policy == PolicySort[0,1])[0,1].item()
		    actionPolicyPolicyvalue2nd = PolicySort[0,1]

		    action = actionPolicy

		    IGvalues = np.loadtxt(f'/data2/mainul/explainableAIResultsMultiplePatientCases/AllTrainingStepsThemSelves/PaperInitLSTM{net}/{patient}attributionStateRep{i}.txt')
		    IGhx = np.loadtxt(f'/data2/mainul/explainableAIResultsMultiplePatientCases/AllTrainingStepsThemSelves/PaperInitLSTM{net}/{patient}attributionhxRep{i}.txt')
		    IGcx = np.loadtxt(f'/data2/mainul/explainableAIResultsMultiplePatientCases/AllTrainingStepsThemSelves/PaperInitLSTM{net}/{patient}attributioncxRep{i}.txt')   

		    SumIGvalues = np.sum(IGvalues)
		    absoluteSumIGvalues = np.sum(np.abs(IGvalues))		    
		    CurrMem = np.sum(IGhx)
		    TotalMem = np.sum(IGcx)
		    print('action', action)

		    color = IGvalues

		    ColorPTV = color[0: 100]
		    ColorBladder = color[100: 200]
		    ColorRectum = color[200: 300]

		    actionValues = np.arange(18)
		    actionStrings = [r"$inc\_t_{PTV}$", r"$dec\_t_{PTV}$", r"$inc\_t_{BLA}$", r"$dec\_t_{BLA}$", r"$inc\_t_{REC}$", r"$dec\_t_{REC}$", r'$inc\_\lambda_{PTV}$', r'$dec\_\lambda_{PTV}$', r'$inc\_\lambda_{BLA}$', r'$dec\_\lambda_{BLA}$', r'$inc\_\lambda_{REC}$', r'$dec\_\lambda_{REC}$', r'$inc\_V_{PTV}$', r'$dec\_V_{PTV}$', r'$inc\_V_{BLA}$', r'$dec\_V_{BLA}$', r'$inc\_V_{REC}$', r'$dec\_V_{REC}$']

		    actionDictionary = {value: label for value, label in zip(actionValues, actionStrings)}

		    print(Y.shape)

		    Y = np.reshape(Y, (100, 3), order='F')

		    y_ptv = Y[:, 0]
		    y_bladder = Y[:, 1]
		    y_rectum = Y[:, 2]

		    x_ptv = np.linspace(1, 1.15, 100)
		    x_bladder = np.linspace(0.6, 1.1, 100)
		    x_rectum = np.linspace(0.6, 1.1, 100)

			# Create a plot
		    plt.figure(figsize=(10, 6))

		    x_positions = [0.755, 0.812, 0.881, 0.943, 1.006, 1.1]
		    y_positions = [0.2, 0.3, 0.4, 0.55]

		    for x_pos in x_positions:
		        plt.axvline(x=x_pos, color='black', linestyle='-', alpha=0.7)

		    for y_pos in y_positions:
		        plt.axhline(y=y_pos, color='black', linestyle='-', alpha=0.7)

		    background = np.loadtxt(f'/data2/mainul/explainableAIResultsMultiplePatientCases/AllTrainingStepsThemSelves/PaperInitLSTM{net}/backgroundForIGLSTM.txt')
		    plt.title(f'Patient {patient} step:{i} actionPolicy{actionDictionary[action]} policy{actionPolicyPolicyvalue:.4f} \nbackground {background[action]:.4f}, IGSumCheck {SumIGvalues:.4f}, CurrMem {CurrMem:.4f}, TotalMem {TotalMem}')
		    
		    plt.scatter(x_ptv, y_ptv, c = ColorPTV, vmin=vmin, vmax=vmax, cmap = 'coolwarm', label = 'PTV')
		    plt.scatter(x_bladder, y_bladder, c =  ColorBladder, vmin=vmin, vmax=vmax, cmap = 'coolwarm', label='Bladder')
		    plt.scatter(x_rectum, y_rectum, c = ColorRectum, vmin=vmin, vmax=vmax, cmap = 'coolwarm', label='Rectum')
		    plt.xlim(0.6, 1.2)
		    plt.ylim(0, 1.1)



			# Find the first point from the left for each scatter plot
		    ptv_first_point = (x_ptv.min(), y_ptv[x_ptv.argmin()])  # Coordinates of the first point from the left
		    bladder_first_point = (x_bladder.min(), y_bladder[x_bladder.argmin()])  # Coordinates of the first point from the left
		    rectum_first_point = (x_rectum.min(), y_rectum[x_rectum.argmin()])  # Coordinates of the first point from the left

			# Update the annotations
		    plt.annotate(
			    'PTV', xy=ptv_first_point, 
			    xytext=(ptv_first_point[0] + 0.1, ptv_first_point[1] + 0.1),
			    arrowprops=dict(facecolor='black', arrowstyle='->', shrinkA = 5, shrinkB=5, mutation_scale=10), fontsize=10
		    )
		    plt.annotate(
			    'Bladder', xy=bladder_first_point, 
			    xytext=(bladder_first_point[0] - 0.2, bladder_first_point[1] + 0.1),
			    arrowprops=dict(facecolor='black', arrowstyle='->', shrinkA = 5, shrinkB=5, mutation_scale=10), fontsize=10
		    )
		    plt.annotate(
			    'Rectum', xy=rectum_first_point, 
			    xytext=(rectum_first_point[0] + 0.2, rectum_first_point[1] - 0.1),
			    arrowprops=dict(facecolor='black', arrowstyle='->', shrinkA = 5, shrinkB=5, mutation_scale=10), fontsize=10
		    )

		    plt.colorbar()

		    figureSavePath = f'/data2/mainul/explainableAIResultsMultiplePatientCases/AllTrainingStepsThemSelves/PaperInitLSTM{net}/figures/'
		    os.makedirs(figureSavePath, exist_ok = True)
		    plt.savefig(f'/data2/mainul/explainableAIResultsMultiplePatientCases/AllTrainingStepsThemSelves/PaperInitLSTM{net}/figures/{patient}IGValuesLSTMGraphCombinedStep{i}.png', dpi= 1200)

		    plt.close()
