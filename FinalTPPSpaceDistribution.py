import numpy as np
import matplotlib.pyplot as plt
import re


test_set = [ '008', '009', '010', '013', '014', '015', '016', '017', '018', '020', '022', '023', '025', '026', '027', '028', '030', '031', '036', '037', '039', '043', '045', '046', '054', '057', '061', '065', '066', '068', '070', '073', '074', '077', '080', '081', '083', '084', '085', '087', '088', '091', '092', '093', '095', '097', '098']

InitalNines = []
for patient in test_set:
    TPPs = np.load(f"/data2/mainul/explainableAIResultsMultiplePatientCases/AllTrainingStepsThemSelves/PaperInitLSTM99999/dataWithPlanscoreRun/{patient}tpptuning120499.npz")

    if TPPs['l10'][0] == 9.0:
        InitalNines.append(patient)

test_setWithoutNines = [x for x in test_set if x not in InitalNines]

test_set = test_setWithoutNines[:]

NetSet = ['99999', '120499', '139999', '159999', '179999', '199999']

AgentList = ['Agent_10', 'Agent_C', 'Agent_14', 'Agent_16', 'Agent_18', 'Agent_20']

AllTPPsAllNet = []

for net in NetSet:

    AllTPPsPerPatient = []
    for j in range(5):
        if j == 0:
            for patient in test_set:
                TPPs = np.load(f"/data2/mainul/explainableAIResultsMultiplePatientCases/AllTrainingStepsThemSelves/PaperInitLSTM{net}/dataWithPlanscoreRun/{patient}tpptuning120499.npz")

                if TPPs['l10'][np.nonzero(TPPs['l10'])[0][-1]] != 9.0:
                    continue

                FinalTPPs = np.zeros((9))
                for i in range(1,10):
                    FinalTPPs[i-1] = TPPs[f'l{i}'][np.nonzero(TPPs[f'l{i}'])[0][-1]]

                AllTPPsPerPatient.append(FinalTPPs)


        else:
            for patient in test_set:
                TPPs = np.load(f"/data2/mainul/explainableAIResultsMultiplePatientCases/AllTrainingStepsThemSelves{j}/PaperInitLSTM{net}/dataWithPlanscoreRun/{patient}tpptuning120499.npz")

                if TPPs['l10'][np.nonzero(TPPs['l10'])[0][-1]] != 9.0:
                    continue

                FinalTPPs = np.zeros((9))
                for i in range(1,10):
                    FinalTPPs[i-1] = TPPs[f'l{i}'][np.nonzero(TPPs[f'l{i}'])[0][-1]]

                AllTPPsPerPatient.append(FinalTPPs)

    AllTPPsAllNet.append(AllTPPsPerPatient)

for i in range(9):
    with open("output.txt", "a") as f:
        f.write(f"{np.array(AllTPPsAllNet[3])[:,i]}\n")


for i in range(6):
    print('length', len(AllTPPsAllNet[i]))

TPPList = [r"$t_{PTV}$", r"$t_{BLA}$", r"$t_{REC}$", r'$\lambda_{PTV}$', r'$\lambda_{BLA}$', r'$\lambda_{REC}$', r'$V_{PTV}$', r'$V_{BLA}$', r'$V_{REC}$']


cmap = plt.get_cmap('jet')
colorArray = [cmap(i) for i in np.linspace(0, 1, 6)]
colorArray = ['black', 'black', 'black', 'black', 'black', 'black']

i = 5

fig = plt.figure(figsize=(10, 4))

# Create subplots using the GridSpec
main_ax = fig.add_axes([0.2, 0.15, 0.6, 0.8])
size_ax = fig.add_axes([0.03, 0.3, 0.06, 0.4])  # left of main plot
size_ax.axis("off")

legend_sizes =  [40, 80, 120, 160, 200]
legend_y = np.linspace(0.8, 0.2, len(legend_sizes))
for m, size in enumerate(legend_sizes):
    size_ax.scatter(0.475, legend_y[m], s=legend_sizes[m]*5.5, color='black', alpha=0.6)
    size_ax.text(0.53, legend_y[m], f"{legend_sizes[m]}", va='center', fontsize=25, ha = 'right')

for k in range(9):
    HistMin = -2.0
    HistMax = 2.0

    binEdges = np.linspace(HistMin, HistMax, 21)

    binSize = np.array([(HistMax-HistMin)/20])

    bin_indices = np.digitize(np.log10(np.array(AllTPPsAllNet[i])[:,k]), bins=binEdges, right=False)

    result = []
    IntensityValueSum = np.zeros((20))

    for l in range(1, len(binEdges)):
        indices_in_bin = np.where(bin_indices == l)[0]
        result.append(indices_in_bin.tolist())

        IntensityValueSum[l-1] = indices_in_bin.size

    print('IntensityValueSum', IntensityValueSum)
    for m in range(20):

        if k == 0 and m == 0:
            main_ax.scatter(np.array([TPPList[k]]), np.array([HistMin])+ binSize*0.5+ binSize*m, color = 'black', label = f'{AgentList[i]}', s = IntensityValueSum[m]*5.5)
        else:
            main_ax.scatter(np.array([TPPList[k]]), np.array([HistMin])+ binSize*0.5+ binSize*m, color = 'black', s = IntensityValueSum[m]*5.5)

main_ax.set_xlabel('Treatment Planning Parameters', fontsize = 30)

main_ax.set_ylabel('Value (log)', fontsize = 30)

main_ax.tick_params(axis='both', which='major', labelsize=30)
size_ax.tick_params(axis='both', which='major', labelsize=30)
main_ax.legend(fontsize =20)

plt.tight_layout()
plt.show()
plt.close()

