import numpy as np
import matplotlib.pyplot as plt
from numpy import dot
from numpy.linalg import norm
import pickle


test_set = [ '008', '009', '010', '013', '014', '015', '016', '017', '018', '020', '022', '023', '025', '026', '027', '028', '030', '031', '036', '037', '039', '043', '045', '046', '054', '057', '061', '065', '066', '068', '070', '073', '074', '077', '080', '081', '083', '084', '085', '087', '088', '091', '092', '093', '095', '097', '098']

rel_StepE2 = [1,2,1,2,4,3]
rel_StepC= [1,2,9,8,2,2]


NetSet = ['99999', '120499', '139999', '159999', '179999', '199999']


CriteriaPoints = [1.1,0,0,0.2-0.05,0.3-0.05,0.4-0.05,0.55-0.05,0.2-0.05,0.3-0.05,0.4-0.05,0.55-0.05]

CriteriaPointsDosePTV = [1.1]
CriteriaPointsVolumePTV = [0.01]
CriteriaPointsDoseOAR = [0.812, 0.881, 0.943, 1.006, 0.755, 0.812, 0.881, 0.943]
CriteriaPointsVolumeOAR = [0.2-0.05,0.3-0.05,0.4-0.05,0.55-0.05,0.2-0.05,0.3-0.05,0.4-0.05,0.55-0.05]

AllNetExpectationArrayForm = []

def GeneratingOrginialScore(scoreAll):
    CriteriaPoints1 = [1.1,0,0,0.2,0.3,0.4,0.55,0.2,0.3,0.4,0.55]
    realScoreAll = np.zeros((11))

    for i in range(11):
        if i == 1 or i == 2:
            continue

        if i == 0:
            score = (scoreAll[i] - CriteriaPoints1[i])
            if score >= 0:
                score = 0
            if score < 0:
                score = 1

        else:
            score = (scoreAll[i] - CriteriaPoints1[i])/(-0.05)
            if score > 1:
                score = 1
            if score < 0:
                score = 0

        realScoreAll[i] = score

    return realScoreAll


indicesforCriteriaPointsOAR = [int(((CriteriaPointsDoseOAR[i]-0.6)/(1.10-0.6))*100)-1 for i in range(len(CriteriaPointsDoseOAR))]
indicesforCriteriaPointsPTV = [int(((CriteriaPointsDosePTV[i]-1.0)/(1.15-1.0))*100)-1 for i in range(len(CriteriaPointsDosePTV))]


for net in NetSet:
    AllNetExpectation = []
    for patient in test_set:

        TPPs = np.load(f"/data2/mainul/explainableAIResultsMultiplePatientCases/AllTrainingStepsThemSelves/PaperInitLSTM{net}/dataWithPlanscoreRun/{patient}tpptuning120499.npz")

        stepNumber = TPPs['l1'].nonzero()[0].size-1

        AllStepExpectation = 0

        for step in range(stepNumber):
            print('step', step)

            Y = np.load(f"/data2/mainul/explainableAIResultsMultiplePatientCases/AllTrainingStepsThemSelves/PaperInitLSTM{net}/dataWithPlanscoreRun/{patient}xDVHY120499step{step}.npy")            
            Y = np.reshape(Y, (100, 3), order='F')
            y_ptv = Y[:, 0]
            y_bladder = Y[:, 1]
            y_rectum = Y[:, 2]

            ViolationsPTV = y_ptv[indicesforCriteriaPointsPTV] - CriteriaPointsVolumePTV
            ViolationsOAR = np.concatenate((y_bladder[indicesforCriteriaPointsOAR[0:4]]- CriteriaPointsVolumeOAR[0:4] , y_rectum[indicesforCriteriaPointsOAR[4:8]] - CriteriaPointsVolumeOAR[4:8]))


            scoreallBefore = np.load(f'/data2/mainul/explainableAIResultsMultiplePatientCases/AllTrainingStepsThemSelves/PaperInitLSTM{net}/dataWithPlanscoreRun/{patient}/step'+str(step)+'Beforeaction'+'scoreall.npy')
            Policy = np.load(f'/data2/mainul/explainableAIResultsMultiplePatientCases/AllTrainingStepsThemSelves/PaperInitLSTM{net}/dataWithPlanscoreRun/{patient}Policy120499step{step}.npy')

            PolicySort = np.sort(Policy, axis = 1)[:, ::-1]
            actionPolicy2nd = np.argwhere(Policy == PolicySort[0,1])[0,1].item()

            violations = np.zeros((3))
            violations[0] = ViolationsPTV[0]
            violations[1] = np.sum(ViolationsOAR[0:4])
            violations[2] = np.sum(ViolationsOAR[4:8])

            actionPolicy = [np.argmax(Policy)]
            OneStepQuality = []
            for action in range(18):

                scoreallAfter = np.load(f'/data2/mainul/explainableAIResultsMultiplePatientCases/AllTrainingStepsThemSelves/PaperInitLSTM{net}/dataWithPlanscoreRun/{patient}/step'+str(step)+'action'+str(action)+'scoreall.npy')
                
                AllCritReward= np.zeros((11))

                # Similarity Method 2 block ==========================================================================================
                for i in range(11):

                    if scoreallBefore[0,i]>CriteriaPoints[i]:
                        AllCritReward[i] = (scoreallBefore[0,i]-max(CriteriaPoints[i], scoreallAfter[0,i]))
                    elif scoreallAfter[0,i]> CriteriaPoints[i]:
                        AllCritReward[i] = (max(scoreallBefore[0,i],CriteriaPoints[i]) - scoreallAfter[0,i])
                #=====================================================================================================================

                # Similarity Method 1 block =========================================================================================
                AllCritReward += GeneratingOrginialScore(scoreallAfter[0,:])- GeneratingOrginialScore(scoreallBefore[0,:])
                # ===================================================================================================================
                
                OrganSpecificReward = np.zeros((3))
                OrganSpecificReward[0] = AllCritReward[0]
                OrganSpecificReward[1] = np.sum(AllCritReward[3:7])
                OrganSpecificReward[2] = np.sum(AllCritReward[7:11])


                IG = np.loadtxt(f"/data2/mainul/explainableAIResultsMultiplePatientCases/AllTrainingStepsThemSelves/PaperInitLSTM{net}/{patient}attributionStateRep{step}action{action}.txt")

                OrganSpecificIG = np.zeros((3))
                OrganSpecificIG[0] = np.sum(IG[0:100])
                OrganSpecificIG[1] = np.sum(IG[100:200])
                OrganSpecificIG[2] = np.sum(IG[200:300])

                if np.linalg.norm(OrganSpecificReward)>0:
                    OneStepQuality.append(dot(OrganSpecificReward, OrganSpecificIG)/((np.linalg.norm(OrganSpecificReward)*np.linalg.norm(OrganSpecificIG))))
                else:
                    OneStepQuality.append(0)

            AllStepExpectation+=dot(OneStepQuality, Policy[0,:])

        AllNetExpectation.append(AllStepExpectation/stepNumber)

    AllNetExpectationArrayForm.append(AllNetExpectation)


AllNetExpectationArrayForm1 = []

for net in NetSet:
    AllNetExpectation = []
    for patient in test_set:

        TPPs = np.load(f"/data2/mainul/explainableAIResultsMultiplePatientCases/AllTrainingStepsThemSelves1/PaperInitLSTM{net}/dataWithPlanscoreRun/{patient}tpptuning120499.npz")

        stepNumber = TPPs['l1'].nonzero()[0].size-1

        AllStepExpectation = 0

        for step in range(stepNumber):

            Y = np.load(f"/data2/mainul/explainableAIResultsMultiplePatientCases/AllTrainingStepsThemSelves1/PaperInitLSTM{net}/dataWithPlanscoreRun/{patient}xDVHY120499step{step}.npy")            
            Y = np.reshape(Y, (100, 3), order='F')
            y_ptv = Y[:, 0]
            y_bladder = Y[:, 1]
            y_rectum = Y[:, 2]

            ViolationsPTV = y_ptv[indicesforCriteriaPointsPTV] - CriteriaPointsVolumePTV
            ViolationsOAR = np.concatenate((y_bladder[indicesforCriteriaPointsOAR[0:4]]- CriteriaPointsVolumeOAR[0:4] , y_rectum[indicesforCriteriaPointsOAR[4:8]] - CriteriaPointsVolumeOAR[4:8]))

            scoreallBefore = np.load(f'/data2/mainul/explainableAIResultsMultiplePatientCases/AllTrainingStepsThemSelves1/PaperInitLSTM{net}/dataWithPlanscoreRun/{patient}/step'+str(step)+'Beforeaction'+'scoreall.npy')
            Policy = np.load(f'/data2/mainul/explainableAIResultsMultiplePatientCases/AllTrainingStepsThemSelves1/PaperInitLSTM{net}/dataWithPlanscoreRun/{patient}Policy120499step{step}.npy')

            PolicySort = np.sort(Policy, axis = 1)[:, ::-1]
            actionPolicy2nd = np.argwhere(Policy == PolicySort[0,1])[0,1].item()

            violations = np.zeros((3))
            violations[0] = ViolationsPTV[0]
            violations[1] = np.sum(ViolationsOAR[0:4])
            violations[2] = np.sum(ViolationsOAR[4:8])

            actionPolicy = [np.argmax(Policy)]
            OneStepQuality = []
            for action in range(18):

                scoreallAfter = np.load(f'/data2/mainul/explainableAIResultsMultiplePatientCases/AllTrainingStepsThemSelves1/PaperInitLSTM{net}/dataWithPlanscoreRun/{patient}/step'+str(step)+'action'+str(action)+'scoreall.npy')
                
                AllCritReward= np.zeros((11))

                # Similarity Method 2 block ==========================================================================================
                for i in range(11):

                    if scoreallBefore[0,i]>CriteriaPoints[i]:
                        AllCritReward[i] = (scoreallBefore[0,i]-max(CriteriaPoints[i], scoreallAfter[0,i]))
                    elif scoreallAfter[0,i]> CriteriaPoints[i]:
                        AllCritReward[i] = (max(scoreallBefore[0,i],CriteriaPoints[i]) - scoreallAfter[0,i])
                #=====================================================================================================================

                # Similarity Method 1 block =========================================================================================
                # AllCritReward += GeneratingOrginialScore(scoreallAfter[0,:])- GeneratingOrginialScore(scoreallBefore[0,:])
                # ===================================================================================================================
                
                OrganSpecificReward = np.zeros((3))
                OrganSpecificReward[0] = AllCritReward[0]
                OrganSpecificReward[1] = np.sum(AllCritReward[3:7])
                OrganSpecificReward[2] = np.sum(AllCritReward[7:11])
                
                IG = np.loadtxt(f"/data2/mainul/explainableAIResultsMultiplePatientCases/AllTrainingStepsThemSelves1/PaperInitLSTM{net}/{patient}attributionStateRep{step}action{action}.txt")

                OrganSpecificIG = np.zeros((3))
                OrganSpecificIG[0] = np.sum(IG[0:100])
                OrganSpecificIG[1] = np.sum(IG[100:200])
                OrganSpecificIG[2] = np.sum(IG[200:300])

                if np.linalg.norm(OrganSpecificReward)>0:
                    OneStepQuality.append(dot(OrganSpecificReward, OrganSpecificIG)/((np.linalg.norm(OrganSpecificReward)*np.linalg.norm(OrganSpecificIG))))
                else:
                    OneStepQuality.append(0)

            AllStepExpectation+=dot(OneStepQuality, Policy[0,:])

        AllNetExpectation.append(AllStepExpectation/stepNumber)

    AllNetExpectationArrayForm1.append(AllNetExpectation)


AllNetExpectationArrayFormCombined = np.concatenate((AllNetExpectationArrayForm, AllNetExpectationArrayForm1), axis = 1)

AgentNames = ['Agent_10', 'Agent_C', 'Agent_14', 'Agent_16', 'Agent_18', 'Agent_20']

Colors = ['blue', 'orange', 'green', 'red', 'purple', 'brown']

np.save('/data4/mainul/ReviewerCommentXAI/ReasonabilityMethod2', AllNetExpectationArrayFormCombined )
print(len(AllNetExpectationArrayFormCombined[0]))

for j in range(0,2):
    Cmean = []
    CStd = []
    Tot = 0
    for i in range(len(AllNetExpectationArrayFormCombined[j])):
      Tot += AllNetExpectationArrayFormCombined[j][i]
      Cmean.append(Tot/(i+1))
      CStd.append(np.std(AllNetExpectationArrayFormCombined[j][0:i+1]))

    print('Cmean', Cmean[i], CStd[i])

    # plt.errorbar(np.arange(len(AllNetExpectationArrayFormCombined[j])), Cmean, yerr = CStd, label = f'{NetSet[j]}-{round(CStd[i],4)}')
    plt.plot(np.arange(len(AllNetExpectationArrayFormCombined[j])), Cmean,color = Colors[j],  label = f'{AgentNames[j]}', linewidth = 2.5)
    plt.fill_between(np.arange(len(AllNetExpectationArrayFormCombined[j])), np.array(Cmean) - np.array(CStd), np.array(Cmean) + np.array(CStd), color = Colors[j], alpha=0.3, label='±1 Std Dev')



plt.xlabel('Number of Patient', fontsize = 30)
plt.ylabel('Reasonability Index', fontsize = 30)
plt.xlim(0,len(AllNetExpectationArrayFormCombined[j])-1)
plt.ylim(-0.05,0.40)
plt.tick_params(axis='both', which='major', labelsize=30)
plt.legend(loc='lower center', ncol=4, fontsize = 20)
plt.tick_params(axis='both', which='major', labelsize=30) 
plt.show()
plt.close()

for j in range(2,4):
    Cmean = []
    CStd = []
    Tot = 0
    for i in range(len(AllNetExpectationArrayFormCombined[j])):
      Tot += AllNetExpectationArrayFormCombined[j][i]
      Cmean.append(Tot/(i+1))
      CStd.append(np.std(AllNetExpectationArrayFormCombined[j][0:i+1]))

    print('Cmean', Cmean[i], CStd[i])

    plt.plot(np.arange(len(AllNetExpectationArrayFormCombined[j])), Cmean,color = Colors[j],  label = f'{AgentNames[j]}', linewidth = 2.5)
    plt.fill_between(np.arange(len(AllNetExpectationArrayFormCombined[j])), np.array(Cmean) - np.array(CStd), np.array(Cmean) + np.array(CStd), color = Colors[j], alpha=0.3, label='±1 Std Dev')




plt.xlabel('Number of Patient', fontsize = 30)
plt.ylabel('Reasonability Index', fontsize = 30)
plt.xlim(0,len(AllNetExpectationArrayFormCombined[j])-1)
plt.ylim(-0.05,0.40)
plt.tick_params(axis='both', which='major', labelsize=30)
plt.legend(loc='lower center', ncol=4, fontsize = 20)
plt.tick_params(axis='both', which='major', labelsize=30) 
plt.show()
plt.close()

for j in range(4,6):
    Cmean = []
    CStd = []
    Tot = 0
    for i in range(len(AllNetExpectationArrayFormCombined[j])):
      Tot += AllNetExpectationArrayFormCombined[j][i]
      Cmean.append(Tot/(i+1))
      CStd.append(np.std(AllNetExpectationArrayFormCombined[j][0:i+1]))

    print('Cmean', Cmean[i], CStd[i])

    plt.plot(np.arange(len(AllNetExpectationArrayFormCombined[j])), Cmean,color = Colors[j],  label = f'{AgentNames[j]}', linewidth = 2.5)
    plt.fill_between(np.arange(len(AllNetExpectationArrayFormCombined[j])), np.array(Cmean) - np.array(CStd), np.array(Cmean) + np.array(CStd), color = Colors[j], alpha=0.3, label='±1 Std Dev')




plt.xlabel('Number of Patient', fontsize = 30)
plt.ylabel('Reasonability Index', fontsize = 30)
plt.xlim(0,len(AllNetExpectationArrayFormCombined[j])-1)
plt.ylim(-0.05,0.40)
plt.tick_params(axis='both', which='major', labelsize=30)
plt.legend(loc='lower center', ncol=4, fontsize = 20)
plt.tick_params(axis='both', which='major', labelsize=30) 
plt.show()
plt.close()

