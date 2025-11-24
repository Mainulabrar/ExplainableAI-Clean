from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
from sklearn.preprocessing import normalize
import numpy as np
import matplotlib.pyplot as plt
import pickle

net = '159999'

directoryOut1 = f"/data4/mainul/ReviewerCommentXAI/LSTMAnalysisFakeDVHMultipleSteps/{net}"
directoryOut2 = f"/data4/mainul/ReviewerCommentXAI/LSTMAnalysisFakeZeroDVHMultipleSteps/{net}"
directoryOut3 = f"/data4/mainul/ReviewerCommentXAI/LSTMAnalysisFakeHotPTVDVHMultipleSteps/{net}"
directoryOut4 = f"/data4/mainul/ReviewerCommentXAI/LSTMAnalysisFakeHotBlaDVHMultipleSteps/{net}"
directoryOut5 = f"/data4/mainul/ReviewerCommentXAI/LSTMAnalysisFakeHotRecDVHMultipleSteps/{net}"
directoryOut6 = f"/data4/mainul/ReviewerCommentXAI/LSTMAnalysisFakeHotPTVRecDVHMultipleSteps/{net}"
directoryOut7 = f"/data4/mainul/ReviewerCommentXAI/LSTMAnalysisFakeHotPTVBlaDVHMultipleSteps/{net}"
directoryOut8 = f"/data4/mainul/ReviewerCommentXAI/LSTMAnalysisFakeHotBlaRecDVHMultipleSteps/{net}"

data1 = []
data2 = []
data3 = []
data4 = []
data5 = []
data6 = []
data7 = []
data8 = []

for i in range(10):
    data1.append(np.load(directoryOut1 + f'/cxForFlat159999step{i}.npy')[0,:])
    data2.append(np.load(directoryOut2 + f'/cxForFlat159999step{i}.npy')[0,:])
    data3.append(np.load(directoryOut3 + f'/cxForFlat159999step{i}.npy')[0,:])
    data4.append(np.load(directoryOut4 + f'/cxForFlat159999step{i}.npy')[0,:])
    data5.append(np.load(directoryOut5 + f'/cxForFlat159999step{i}.npy')[0,:])
    data6.append(np.load(directoryOut6 + f'/cxForFlat159999step{i}.npy')[0,:])
    data7.append(np.load(directoryOut7 + f'/cxForFlat159999step{i}.npy')[0,:])
    data8.append(np.load(directoryOut8 + f'/cxForFlat159999step{i}.npy')[0,:])

groups = [data1, data2, data3, data4, data5, data6, data7, data8]


print()

labels = np.concatenate([[i]*len(g) for i, g in enumerate(groups)])
X = np.vstack(groups)                       

print(X.shape)


X_unit = normalize(X, norm='l2')


tsne = TSNE(
    n_components=2,
    perplexity=5,          # must be < n_samples; with ~20 samples, 5–7 is typical
    # metric='euclidean',       # focus on angles/directions
    metric = 'cosine',
    # metric = 'euclidean',
    init ='pca',            # just the starting layout; no dimensionality reduction here
    # init = 'random',
    # learning_rate='auto',
    learning_rate = 50,
    random_state=0
)


X2 = tsne.fit_transform(X_unit)


# Plot with distinct colors/markers per group
colors  = plt.cm.tab10(np.linspace(0, 1, len(groups)))
colors = ['blue', 'red', 'black', 'cyan', 'brown', 'green', 'gold', 'magenta']
markers = ['o', 's', '^', 'D', 'P', 'X', 'v', '<', '>', '*']  # will cycle if >10
cases = ['All', 'None', 'PTV', 'Bla', 'Rec', 'PTV+Rec','PTV+Bla', 'Bla+Rec']

fig, ax = plt.subplots(figsize=(6,5))
start = 0
for i, g in enumerate(groups):
    n = len(g)
    ax.scatter(X2[start:start+n, 0], X2[start:start+n, 1],
               s=200, alpha=0.6, c=[colors[i]], marker=markers[i % len(markers)],
               label=cases[i])
    start += n


ax.set_ylabel('Dim 2 (t-SNE)', fontsize = 25)

ax.set_xlabel('Dim 1 (t-SNE)', fontsize = 25)

ax.legend(ncol = 2, fontsize=20, loc = 'lower right')
plt.tick_params(axis='both', which='major', labelsize=25)
plt.tight_layout(); plt.show()
plt.close()