import numpy as np
import matplotlib.pyplot as plt
from numpy import dot
from numpy.linalg import norm


test_set = ['013',
 '022',
 '023',
 '026',
 '028',
 '037',
 '043',
 '054',
 '057',
 '068',
 '073',
 '074',
 '077',
 '081',
 '085',
 '087',
 '088',
 '091',
 '092',
 '097',
 '098']

test_set = [ '008', '009', '010', '013', '014', '015', '016', '017', '018', '020', '022', '023', '025', '026', '027', '028', '030', '031', '036', '037', '039', '043', '045', '046', '054', '057', '061', '065', '066', '068', '070', '073', '074', '077', '080', '081', '083', '084', '085', '087', '088', '091', '092', '093', '095', '097', '098']


InitalNines = []
for patient in test_set:
    TPPs = np.load(f"/data2/mainul/explainableAIResultsMultiplePatientCases/AllTrainingStepsThemSelves/PaperInitLSTM99999/dataWithPlanscoreRun/{patient}tpptuning120499.npz")

    if TPPs['l10'][0] == 9.0:
        InitalNines.append(patient)

test_setWithoutNines = [x for x in test_set if x not in InitalNines]

test_set = test_setWithoutNines[:]


rel_StepE2 = [1,2,1,2,4,3]
rel_StepC= [1,2,9,8,2,2]

NetSet = ['120499','159999', '199999']
NetSet = ['99999', '120499', '139999', '159999', '179999', '199999']

CriteriaPoints = [1.1,0,0,0.2-0.05,0.3-0.05,0.4-0.05,0.55-0.05,0.2-0.05,0.3-0.05,0.4-0.05,0.55-0.05]

CriteriaPointsDosePTV = [1.1]
CriteriaPointsVolumePTV = [0.01]
CriteriaPointsDoseOAR = [0.812, 0.881, 0.943, 1.006, 0.755, 0.812, 0.881, 0.943]
CriteriaPointsVolumeOAR = [0.2-0.05,0.3-0.05,0.4-0.05,0.55-0.05,0.2-0.05,0.3-0.05,0.4-0.05,0.55-0.05]

AllNetEntropyArrayForm = []


AgentNames = ['Agent_10', 'Agent_C', 'Agent_14', 'Agent_16', 'Agent_18', 'Agent_20']

Colors = ['blue', 'orange', 'green', 'red', 'purple', 'brown']


for net in NetSet:
    AllNetEntropy = []
    for patient in test_set:

        TPPs = np.load(f"/data2/mainul/explainableAIResultsMultiplePatientCases/AllTrainingStepsThemSelves/PaperInitLSTM{net}/dataWithPlanscoreRun/{patient}tpptuning120499.npz")

        stepNumber = TPPs['l1'].nonzero()[0].size-1

        AllStepEntropy = 0

        for step in range(stepNumber):

            Policy = np.load(f'/data2/mainul/explainableAIResultsMultiplePatientCases/AllTrainingStepsThemSelves/PaperInitLSTM{net}/dataWithPlanscoreRun/{patient}Policy120499step{step}.npy')

            Entropy = -np.sum(Policy[0,:]*np.log(Policy[0,:]))

            AllStepEntropy+=Entropy

        AllNetEntropy.append(AllStepEntropy/stepNumber)

    AllNetEntropyArrayForm.append(AllNetEntropy)

AllNetEntropyArrayFormNew = []

for i in range(1,5):
    AllNetEntropyArrayFormNew = []
    for net in NetSet:
        AllNetEntropy = []
        for patient in test_set:

            TPPs = np.load(f"/data2/mainul/explainableAIResultsMultiplePatientCases/AllTrainingStepsThemSelves{i}/PaperInitLSTM{net}/dataWithPlanscoreRun/{patient}tpptuning120499.npz")

            stepNumber = TPPs['l1'].nonzero()[0].size-1

            AllStepEntropy = 0

            for step in range(stepNumber):

                Policy = np.load(f'/data2/mainul/explainableAIResultsMultiplePatientCases/AllTrainingStepsThemSelves{i}/PaperInitLSTM{net}/dataWithPlanscoreRun/{patient}Policy120499step{step}.npy')

                Entropy = -np.sum(Policy[0,:]*np.log(Policy[0,:]))

                AllStepEntropy+=Entropy

            AllNetEntropy.append(AllStepEntropy/stepNumber)

        AllNetEntropyArrayFormNew.append(AllNetEntropy)

    AllNetEntropyArrayForm = np.hstack((AllNetEntropyArrayForm, AllNetEntropyArrayFormNew))

for j in range(2):
    Cmean = []
    CStd = []
    Tot = 0
    for i in range(len(AllNetEntropyArrayForm[j])):
      Tot += AllNetEntropyArrayForm[j][i]
      Cmean.append(Tot/(i+1))
      CStd.append(np.std(AllNetEntropyArrayForm[j][0:i+1]))

    print('Cmean', Cmean[i], CStd[i])

    plt.plot(np.arange(len(AllNetEntropyArrayForm[j])), Cmean,color = Colors[j],  label = f'{AgentNames[j]}', linewidth = 2.5)
    plt.fill_between(np.arange(len(AllNetEntropyArrayForm[j])), np.array(Cmean) - np.array(CStd), np.array(Cmean) + np.array(CStd), color = Colors[j], alpha=0.3, label='±1 Std Dev')



plt.xlabel('Number of Plans', fontsize = 30)
plt.ylabel('Entropy (nats)', fontsize = 30)
plt.xlim(0,len(AllNetEntropyArrayForm[j])-1)
plt.tick_params(axis='both', which='major', labelsize=30) 
plt.ylim(0.5,2.0)
plt.legend(loc='lower center', ncol=4, fontsize = 20)
plt.tick_params(axis='both', which='major', labelsize=30) 
plt.show()
plt.close()



for j in range(2,4):
    Cmean = []
    CStd = []
    Tot = 0
    for i in range(len(AllNetEntropyArrayForm[j])):
      Tot += AllNetEntropyArrayForm[j][i]
      Cmean.append(Tot/(i+1))
      CStd.append(np.std(AllNetEntropyArrayForm[j][0:i+1]))

    print('Cmean', Cmean[i], CStd[i])

    plt.plot(np.arange(len(AllNetEntropyArrayForm[j])), Cmean,color = Colors[j],  label = f'{AgentNames[j]}', linewidth = 2.5)
    plt.fill_between(np.arange(len(AllNetEntropyArrayForm[j])), np.array(Cmean) - np.array(CStd), np.array(Cmean) + np.array(CStd), color = Colors[j], alpha=0.3, label='±1 Std Dev')



plt.xlabel('Number of Plans', fontsize = 30)
plt.ylabel('Entropy (Hartleys)', fontsize = 30)
plt.xlim(0,len(AllNetEntropyArrayForm[j])-1)
plt.tick_params(axis='both', which='major', labelsize=30) 
plt.ylim(0.5,2.0)
plt.legend(loc='lower center', ncol=4, fontsize = 20)
plt.tick_params(axis='both', which='major', labelsize=30) 
plt.show()
plt.close()


for j in range(4,6):
    Cmean = []
    CStd = []
    Tot = 0
    for i in range(len(AllNetEntropyArrayForm[j])):
      Tot += AllNetEntropyArrayForm[j][i]
      Cmean.append(Tot/(i+1))
      CStd.append(np.std(AllNetEntropyArrayForm[j][0:i+1]))

    print('Cmean', Cmean[i], CStd[i])
    
    plt.plot(np.arange(len(AllNetEntropyArrayForm[j])), Cmean,color = Colors[j],  label = f'{AgentNames[j]}', linewidth = 2.5)
    plt.fill_between(np.arange(len(AllNetEntropyArrayForm[j])), np.array(Cmean) - np.array(CStd), np.array(Cmean) + np.array(CStd), color = Colors[j], alpha=0.3, label='±1 Std Dev')



plt.xlabel('Number of Plans', fontsize = 30)
plt.ylabel('Entropy (Hartleys)', fontsize = 30)
plt.xlim(0,len(AllNetEntropyArrayForm[j])-1)
plt.tick_params(axis='both', which='major', labelsize=30) 
plt.ylim(0.5,2.0)
plt.legend(loc='lower center', ncol=4, fontsize = 20)
plt.tick_params(axis='both', which='major', labelsize=30) 
plt.show()
plt.close()
