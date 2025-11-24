from moviepy.video.io.ImageSequenceClip import ImageSequenceClip
from PIL import Image
import numpy as np
import glob

test_set = [ '008', '009', '010', '013', '014', '015', '016', '017', '018', '020', '022', '023', '025', '026', '027', '028', '030', '031', '036', '037', '039', '043', '045', '046', '054', '057', '061', '065', '066', '068', '070', '073', '074', '077', '080', '081', '083', '084', '085', '087', '088', '091', '092', '093', '095', '097', '098']

NetSet = ['99999','120499',  '139999', '159999', '179999', '199999' ]

for net in NetSet:

    for patient in test_set:
        StepNumIndicator = np.load(f'/data2/mainul/explainableAIResultsMultiplePatientCases/AllTrainingStepsThemSelves/PaperInitLSTM{net}/dataWithPlanscoreRun/{patient}tpptuning120499.npz')

        repSize = StepNumIndicator['l1'].nonzero()[0].size
        print('patient', patient, 'net', net, 'repSize', repSize)

        pattern = f'/data2/mainul/explainableAIResultsMultiplePatientCases/AllTrainingStepsThemSelves/PaperInitLSTM{net}/figuresJet/{patient}IGValuesLSTMGraphEpiColorStep*SixPlotsMemoryVectorColorMaxMemOnly1and11Indices.png'

        image_files = sorted(glob.glob(pattern))

        Image.MAX_IMAGE_PIXELS = None

        for file in image_files:
            with Image.open(file) as img:
                img = img.resize((1920, 1080))  # Example: Resize to 1080p resolution
                img.save(file)


        # Create a video from images
        clip = ImageSequenceClip(image_files, fps=1)  # Set frame rate
        clip.write_videofile(f"{patient}animationIGLSTMFourPlotsMemVecMaxMemOnly1and11ind6Patient{patient}Net{net}.mp4", codec="mpeg4") 
