import numpy as np
import matplotlib.pyplot as plt
import math


test_set = [ '008', '009', '010', '013', '014', '015', '016', '017', '018', '020', '022', '023', '025', '026', '027', '028', '030', '031', '036', '037', '039', '043', '045', '046', '054', '057', '061', '065', '066', '068', '070', '073', '074', '077', '080', '081', '083', '084', '085', '087', '088', '091', '092', '093', '095', '097', '098']

NetSet = ['99999','120499', '139999', '159999','179999', '199999']


AgentNames = ['Agent_10', 'Agent_C', 'Agent_14', 'Agent_16', 'Agent_18', 'Agent_20']
AgentNames1 = ['Ag_10', 'Ag_C', 'Ag_14', 'Ag_16', 'Ag_18', 'Ag_20']

Colors = ['blue', 'orange', 'green', 'red', 'purple', 'brown']

AllNetPatient = []

def min_custom(A, B=None):
    if B is None:
        return A
    else:
        return min(A, B)

def max_custom(A, B=None):
    if B is None:
        return A
    else:
        return max(A, B)

def round_up(x):
    nearest_int = round(x)
    if abs(x - nearest_int) <= 0.0001:
        return round(x)
    return x

def count_changes(lst):
    changes = 0
    for i in range(1, len(lst)):
        if lst[i] != lst[i - 1]:
            changes += 1
    return changes


def findStepsRequired(i, f, inc_fac, dec_fac,TPPChangeCount,paramax=None,paramin=None):
    if f>i:
        necessarySteps = round(np.log(f/i)/np.log(inc_fac))

    elif i>f:

        necessarySteps = round(np.log(f/i)/np.log(dec_fac))

    elif i ==f:
        necessarySteps = 0


    return necessarySteps


MaxLimits = [1.2, 1.0, 1.0, None, None, None, 0.3, 1.0, 1.0]
MinLimits = [1.0, None, None,None, None, None, None, None,None]

inc_fac = [1.01, 1.25, 1.25, 1.65, 1.65, 1.65, 1.25, 1.25, 1.25]
dec_fac = [0.91, 0.6, 0.6, 0.6, 0.6, 0.6, 0.8, 0.8, 0.8]



for net in NetSet:
    AllPatient = [] 
    for patient in test_set:

        TPPs = np.load(f"/data2/mainul/explainableAIResultsMultiplePatientCases/AllTrainingStepsThemSelves/PaperInitLSTM{net}/dataWithPlanscoreRun/{patient}tpptuning120499.npz")

        stepNumber = np.argmax(TPPs['l10'])+1

        if TPPs['l10'][0] == 9.0:
            print('has Initial 9', patient)
            continue

        if TPPs['l10'][stepNumber-1] != 9.0:
            continue

        TPPChangeCount = np.zeros((9))
        InitialTPPS = np.zeros((9))
        finalTPPs = np.zeros((9))


        for i in range(9):
            TPPChangeCount[i] =  count_changes(TPPs[f'l{i+1}'][0:stepNumber])
            InitialTPPS[i] = TPPs[f'l{i+1}'][0]
            finalTPPs[i] = TPPs[f'l{i+1}'][stepNumber-1]

        necessarySteps = 0
        for i in range(9):
            necessarySteps+= findStepsRequired(InitialTPPS[i], finalTPPs[i], inc_fac[i], dec_fac[i], TPPChangeCount[i], MaxLimits[i], MinLimits[i])

        AllPatient.append(necessarySteps)

    AllNetPatient.append(AllPatient)


for k in range(1,5):
    AllNetPatientNew = []
    for net in NetSet:
        AllPatient = [] 
        for patient in test_set:

            TPPs = np.load(f"/data2/mainul/explainableAIResultsMultiplePatientCases/AllTrainingStepsThemSelves{k}/PaperInitLSTM{net}/dataWithPlanscoreRun/{patient}tpptuning120499.npz")

            stepNumber = np.argmax(TPPs['l10'])+1

            if TPPs['l10'][0] == 9.0:
                print('has Initial 9', patient)
                continue

            if TPPs['l10'][stepNumber-1] != 9.0:

                continue

            TPPChangeCount = np.zeros((9))
            InitialTPPS = np.zeros((9))
            finalTPPs = np.zeros((9))


            for i in range(9):
                TPPChangeCount[i] =  count_changes(TPPs[f'l{i+1}'][0:stepNumber])
                InitialTPPS[i] = TPPs[f'l{i+1}'][0]
                finalTPPs[i] = TPPs[f'l{i+1}'][stepNumber-1]

            # print(patient)
            necessarySteps = 0
            for i in range(9):
                necessarySteps+= findStepsRequired(InitialTPPS[i], finalTPPs[i], inc_fac[i], dec_fac[i], TPPChangeCount[i], MaxLimits[i], MinLimits[i])

            AllPatient.append(necessarySteps)

        AllNetPatientNew.append(AllPatient)

    AllNetPatient = [a + b for a, b in zip(AllNetPatient, AllNetPatientNew)]


AllNetWiseStep = []
for i in range(6):
    NetWiseStep  = []
    for j in range(39):
        NetWiseStep  = NetWiseStep +[AllNetPatient[i][j], AllNetPatient[i][j+39], AllNetPatient[i][j+78], AllNetPatient[i][j+117], AllNetPatient[i][j+156]]
    AllNetWiseStep.append(NetWiseStep)

np.save('/data4/mainul/ReviewerCommentXAI/AllNetWiseIdealScoreReadyForANOVA',np.array(AllNetWiseStep))

plt.figure(figsize=(10, 4))

for net in range(len(NetSet)):
    plt.bar(AgentNames1[net], np.mean(AllNetPatient[net]), yerr = np.std(AllNetPatient[net]), capsize = 5)
    print(np.mean(AllNetPatient[net]), np.std(AllNetPatient[net]))


plt.xlabel('Agents', fontsize = 30)
plt.ylabel('Necessary Steps', fontsize = 30)
plt.tick_params(axis='both', which='major', labelsize=30)
plt.tick_params(axis='both', which='major', labelsize=30)
plt.show()
plt.close()
