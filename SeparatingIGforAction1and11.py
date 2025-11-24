import matplotlib
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter
import matplotlib.colors as mcolors
matplotlib.use('Agg')
import os
import pickle

test_set = [ '008', '009', '010', '013', '014', '015', '016', '017', '018', '020', '022', '023', '025', '026', '027', '028', '030', '031', '036', '037', '039', '043', '045', '046', '054', '057', '061', '065', '066', '068', '070', '073', '074', '077', '080', '081', '083', '084', '085', '087', '088', '091', '092', '093', '095', '097', '098']


NetSet = ['99999','120499','139999','159999', '179999','199999']

colors = [
    (-0.03, "white"),
    (0.02, "white"),
    (0.022, "yellow"),
    (0.024, "orange"),
    (0.026, "red"),
    (0.028, "firebrick"),
    (0.030, "maroon"),
    (0.032, "darkred"),
]

ColorIndicesHx1AllNet = []
ColorIndicesHx11AllNet = []
ColorIndicesCx1AllNet = []
ColorIndicesCx11AllNet = []

ValueIndicesHx1AllNet = []
ValueIndicesHx11AllNet = []
ValueIndicesCx1AllNet = []
ValueIndicesCx11AllNet = []

ColorIndicesDVH1AllNet = []
ColorIndicesDVH11AllNet = []
ValueIndicesDVH1AllNet = []
ValueIndicesDVH11AllNet = []

cmap = mcolors.LinearSegmentedColormap.from_list("BlueBrown", colors)


for net in NetSet:

    ColorIndicesHx1 = []
    ColorIndicesHx11 = []
    ColorIndicesCx1 = []
    ColorIndicesCx11 = []

    ValueIndicesHx1 = []
    ValueIndicesHx11 = []
    ValueIndicesCx1 = []
    ValueIndicesCx11 = []

    ColorIndicesDVH1 = []
    ColorIndicesDVH11 = []
    ValueIndicesDVH1 = []
    ValueIndicesDVH11 = []

    for patient in test_set:

        directory = f"/data2/mainul/explainableAIResultsMultiplePatientCases/AllTrainingStepsThemSelves/PaperInitLSTM{net}/"
        StepNumIndicator = np.load(directory + f"dataWithPlanscoreRun/{patient}tpptuning120499.npz")

        repSize = StepNumIndicator['l1'].nonzero()[0].size

        barmax = 1
        barmin = -0.5

        for i in range(repSize-1):
            vmax = 0.05
            vmin = -0.05
            PolicyState = []
            for j in range(18):
                PolicyState.append(np.sum(np.loadtxt(directory+f"{patient}attributionStateRep{i}action{j}.txt")))
            
            PolicyState = np.array(PolicyState)
            YOriginal = np.load(directory+f"dataWithPlanscoreRun/{patient}xDVHY120499step{i}.npy")

            Y = YOriginal.copy()
            if i != 0:
               hx = np.load(directory+f"/dataWithPlanscoreRun/{patient}hx120499step{i-1}.npy")
               cx = np.load(directory+f"/dataWithPlanscoreRun/{patient}cx120499step{i-1}.npy")

            else:
               hx = np.zeros((1, 32))
               cx = np.zeros((1, 32))

            actionPolicy = np.argmax(np.load(directory+f'dataWithPlanscoreRun/{patient}Policy120499step{i}.npy'))
            actionPolicyPolicyvalue = np.max(np.load(directory+f'dataWithPlanscoreRun/{patient}Policy120499step{i}.npy'))
            
            Policy = np.load(directory+f"dataWithPlanscoreRun/{patient}Policy120499step{i}.npy")
            PolicySort = np.sort(Policy, axis = 1)[:, ::-1]
            
            action = actionPolicy

            IGvalues = np.loadtxt(directory+f'{patient}attributionStateRep{i}action{actionPolicy}.txt')
            IGhx = np.loadtxt(directory+f'{patient}attributionhxRep{i}action{actionPolicy}.txt')
            IGcx = np.loadtxt(directory+f'{patient}attributioncxRep{i}action{actionPolicy}.txt') 

            print('patient', patient, 'net', net)
            print('Step', i)

            SumIGvalues = np.sum(IGvalues)
            absoluteSumIGvalues = np.sum(np.abs(IGvalues))          
            CurrMem = np.sum(IGhx)
            TotalMem = np.sum(IGcx)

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

            AllhxContributionArray = []
            AllcxContributionArray = []

            for j in range(18):
                AllhxContributionArray.append(np.sum(np.loadtxt(directory+f'{patient}attributionhxRep{i}action{j}.txt')))

            for k in range(18):
                AllcxContributionArray.append(np.sum(np.loadtxt(directory+f'{patient}attributioncxRep{i}action{k}.txt')))

            MaxCxIndex = np.argmax(AllcxContributionArray)


            MaxhxIndex = np.argmax(AllhxContributionArray)

            AllDVHContributionArray = []

            for j in range(18):
                AllDVHContributionArray.append(np.sum(np.loadtxt(directory+f'{patient}attributionStateRep{i}action{j}.txt')))

            MaxDVHIndex = np.argmax(AllDVHContributionArray)

            print('MaxDVHIndex', MaxDVHIndex)

            if MaxDVHIndex not in [1,11]:
                continue

            print('Adding')

            ProknowDoseBla = [0.812, 0.881, 0.943, 1.006]
            ProknowDoseRec = [0.755, 0.812, 0.881, 0.943]
            ProknowDosePTV = [1, 1.1]
            ProKnowVolumPTV = [0.95, 0.01]
            ProknowVolumeOAR = [0.55, 0.4, 0.3, 0.2]
            
            tppStrings = [r"$t_{PTV}$", r"$t_{BLA}$", r"$t_{REC}$", r'$\lambda_{PTV}$', r'$\lambda_{BLA}$', r'$\lambda_{REC}$', r'$V_{PTV}$', r'$V_{BLA}$', r'$V_{REC}$']

            indicesforCriteriaPoints = [int(((ProknowDoseRec[i]-60)/(110-60))*100)-1 for i in range(4)]

            background = np.loadtxt(directory+f'backgroundForIGLSTM.txt')

            IGhx = np.loadtxt(directory+f'{patient}attributionhxRep{i}action{MaxhxIndex}.txt')
            IGcx = np.loadtxt(directory+f'{patient}attributioncxRep{i}action{MaxCxIndex}.txt')

            IGvalues = np.loadtxt(directory+f'{patient}attributionStateRep{i}action{MaxDVHIndex}.txt').reshape(-1, order = 'F')

            masked_IGhx = np.ma.masked_less_equal(IGhx, 0.02)
            masked_IGcx = np.ma.masked_less_equal(IGcx, 0.02)

            if MaxDVHIndex == 1:
                ColorIndicesDVH1.append(IGvalues)
                ValueIndicesDVH1.append(YOriginal)

            if MaxDVHIndex == 11:
                ColorIndicesDVH11.append(IGvalues)
                ValueIndicesDVH11.append(YOriginal)


    ColorIndicesDVH1AllNet.append(ColorIndicesDVH1)
    ColorIndicesDVH11AllNet.append(ColorIndicesDVH11)
    ValueIndicesDVH1AllNet.append(ValueIndicesDVH1)
    ValueIndicesDVH11AllNet.append(ValueIndicesDVH11)

# with open ('/home/mainul/explainableAI/TrainingDifferentSteps/TrainingStepsTesingThemselves/TheHxIndices1all.pkl', 'wb') as f:
#     pickle.dump(ColorIndicesHx1AllNet, f)

# with open ('/home/mainul/explainableAI/TrainingDifferentSteps/TrainingStepsTesingThemselves/TheHxIndices11all.pkl', 'wb') as f:
#     pickle.dump(ColorIndicesHx11AllNet, f)

# with open ('/home/mainul/explainableAI/TrainingDifferentSteps/TrainingStepsTesingThemselves/TheCxIndices1all.pkl', 'wb') as f:
#     pickle.dump(ColorIndicesCx1AllNet, f)

# with open ('/home/mainul/explainableAI/TrainingDifferentSteps/TrainingStepsTesingThemselves/TheCxIndices11all.pkl', 'wb') as f:
#     pickle.dump(ColorIndicesCx11AllNet, f)


with open ('/home/mainul/explainableAI/TrainingDifferentSteps/TrainingStepsTesingThemselves/TheDVHIndices1all.pkl', 'wb') as f:
    pickle.dump(ColorIndicesDVH1AllNet, f)

with open ('/home/mainul/explainableAI/TrainingDifferentSteps/TrainingStepsTesingThemselves/TheDVHIndices11all.pkl', 'wb') as f:
    pickle.dump(ColorIndicesDVH11AllNet, f)

with open ('/home/mainul/explainableAI/TrainingDifferentSteps/TrainingStepsTesingThemselves/TheDVHIndices1Value.pkl', 'wb') as f:
    pickle.dump(ValueIndicesDVH1AllNet, f)

with open ('/home/mainul/explainableAI/TrainingDifferentSteps/TrainingStepsTesingThemselves/TheDVHIndices11Value.pkl', 'wb') as f:
    pickle.dump(ValueIndicesDVH11AllNet, f)


# print(ValueIndicesHx1AllNet)
# with open ('/home/mainul/explainableAI/TrainingDifferentSteps/TrainingStepsTesingThemselves/TheHxIndices1Value.pkl', 'wb') as f:
#     pickle.dump(ValueIndicesHx1AllNet, f)

# with open ('/home/mainul/explainableAI/TrainingDifferentSteps/TrainingStepsTesingThemselves/TheHxIndices11Value.pkl', 'wb') as f:
#     pickle.dump(ValueIndicesHx11AllNet, f)

# with open ('/home/mainul/explainableAI/TrainingDifferentSteps/TrainingStepsTesingThemselves/TheCxIndices1Value.pkl', 'wb') as f:
#     pickle.dump(ValueIndicesCx1AllNet, f)

# with open ('/home/mainul/explainableAI/TrainingDifferentSteps/TrainingStepsTesingThemselves/TheCxIndices11Value.pkl', 'wb') as f:
#     pickle.dump(ValueIndicesCx11AllNet, f)
