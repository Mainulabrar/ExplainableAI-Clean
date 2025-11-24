import numpy as np
import pickle
import matplotlib.cm as cm
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.cm import ScalarMappable
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
from matplotlib import gridspec
import matplotlib

colors = [
    (0.0, "darkblue"),
    (0.2, "blue"),
    (0.4, "cyan"),
    (0.47, "green"),
    (0.48, "white"),
    (0.52, "white"),
    (0.53, "green"),
    (0.6, "yellow"),
    (0.8, "orange"),
    (0.9, "red"),
    (1.0, "darkred"),
]

colors1 = [
    (0.0, "white"),
    (0.02, "white"),
    (0.3, "yellow"),
    (0.6, "orange"),
    (0.8, "maroon"),
    (1.0, "darkred"),
]

cmap = mcolors.LinearSegmentedColormap.from_list("BlueBrown", colors)

norm = mcolors.Normalize(vmin=-0.05, vmax=0.05)
cmap = cm.jet

norm1 = mcolors.Normalize(vmin=0, vmax=50)
cmap1 = mcolors.LinearSegmentedColormap.from_list("BlueBrown", colors1)

NetSet = ['99999', '120499', '139999', '159999', '179999', ' 199999']


with open("/home/mainul/explainableAI/TrainingDifferentSteps/TrainingStepsTesingThemselves/TheHxIndices11Value.pkl", 'rb') as f:
    data = pickle.load(f)

with open("/home/mainul/explainableAI/TrainingDifferentSteps/TrainingStepsTesingThemselves/TheHxIndices11all.pkl", 'rb') as f:
    color = pickle.load(f)

ProknowDoseBlaList = [81.2, 88.1, 94.3, 100.6]
ProknowDoseRecList = [75.5, 81.2, 88.1, 94.3]
ProknowDosePTVList = [100, 110]

AgentList = ['Agent_10', 'Agent_C', 'Agent_14', 'Agent_16', 'Agent_18', 'Agent_20']



ProknowDoseBla = np.array([int((int(((ProknowDoseBlaList[i]-60)/(110-60))*100)-1+100)*0.1) for i in range(4)])
ProknowDoseRec = np.array([int((int(((ProknowDoseRecList[i]-60)/(110-60))*100)-1+200)*0.1) for i in range(4)])
ProknowDosePTV = np.array([int((int(((ProknowDosePTVList[i]-100)/(115-100))*100)-1)*0.1) for i in range(2)])
ProKnowVolumPTV = [0.95, 0.01]
ProknowVolumeOAR = [0.55, 0.40, 0.30, 0.20]
AllProknowDose = np.concatenate((ProknowDosePTV,ProknowDoseBla,ProknowDoseRec))
AllProknoVolume = ProKnowVolumPTV+ProknowVolumeOAR+ProknowVolumeOAR

def split_into_chunks(lst, chunk_size=32):
    return [lst[i:i + chunk_size] for i in range(0, len(lst), chunk_size)]

for i in range(len(NetSet)):
    dataToHistHorz = np.array(data[i])
    colorToHistHorz = np.array(color[i])


    dataToHist = dataToHistHorz.copy()
    colorToHist = colorToHistHorz.copy()

    print(dataToHistHorz)
    print(colorToHistHorz)

    Min = []
    Max = []


    if dataToHistHorz.size > 0:

        fig = plt.figure(figsize=(9, 6))

        # Create subplots using the GridSpec
        main_ax = fig.add_axes([0.2, 0.15, 0.6, 0.8])
        size_ax = fig.add_axes([0.01, 0.3, 0.06, 0.4])  # left of main plot
        size_ax.axis("off")

        legend_sizes =  [30, 80, 140, 200, 260, 320]
        legend_y = np.linspace(0.8, 0.2, len(legend_sizes))
        for m, size in enumerate(legend_sizes):
            size_ax.scatter(0.5, legend_y[m], s=legend_sizes[m]*0.75, color='black', alpha=0.6)
            size_ax.text(0.55, legend_y[m], f"{legend_sizes[m]}", va='center', fontsize=25, ha = 'right')

        main_ax.set_xlim(-0.5, 32 + 0.5)


        sm = ScalarMappable(cmap=cmap, norm=norm)
        sm.set_array([])  # dummy to activate colorbar
        cbar = fig.colorbar(sm, ax=main_ax, orientation='vertical', aspect = 25, pad=0.02)
        cbar.ax.tick_params(labelsize=25)

        for j in range(32):
        # for j in range(30):
              HistMin = np.min(dataToHist[:,j])
              HistMax = np.max(dataToHist[:,j])

              HistMin = -25
              HistMax = 25


              HistMin = -1.3
              HistMax = 1.3

              binEdges = np.linspace(HistMin, HistMax, 21)

              binSize = np.array([(HistMax-HistMin)/20])

              # Step 2: Assign each value to a bin
              bin_indices = np.digitize(dataToHist[:,j], bins=binEdges, right=False)  # bins are 1-based

              # Step 3: Collect indices per bin
              result = []
              colorValueSum = np.zeros((20))
              IntensityValueSum = np.zeros((20))
              for k in range(1, len(binEdges)):
                  indices_in_bin = np.where(bin_indices == k)[0]
                  result.append(indices_in_bin.tolist())

                  if indices_in_bin.size > 0:
                      colorValueSum[k-1] = np.mean(colorToHist[:,j][indices_in_bin])

                  else:
                      colorValueSum[k-1] = 0

                  IntensityValueSum[k-1] = indices_in_bin.size

              for l in range(20):
                  color_mapped = cmap(norm(colorValueSum[l]))
                  color_mapped1 = cmap1(norm1(IntensityValueSum[l]))

                  if j ==0 and l ==0:
                      sc = main_ax.scatter(np.array([j]), np.array([HistMin])+ binSize*0.5+ binSize*l, c = [colorValueSum[l]], cmap = cmap, norm = norm, s = IntensityValueSum[l]*0.75, label = f'{AgentList[i]}' )

                  else:
                      main_ax.scatter(np.array([j]), np.array([HistMin])+ binSize*0.5+ binSize*l, c = [colorValueSum[l]], cmap = cmap, norm = norm, s = IntensityValueSum[l]*0.75)

        main_ax.set_xlabel("Vector Elements", fontsize = 30)
        main_ax.set_ylabel("Vector Values", fontsize = 30)

        main_ax.tick_params(axis='both', which='major', labelsize=30)
        size_ax.tick_params(axis='both', which='major', labelsize=30)
        main_ax.legend(fontsize =20, loc ='upper right')
        plt.show()
        plt.savefig('/data4/mainul/ReviewerCommentXAI/Figure3DVHGrpahs.png')
        plt.close()




