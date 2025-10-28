from fastapi import FastAPI, UploadFile, File, HTTPException
import uvicorn
import torch
import torch.nn as nn
from torchaudio import transforms
import torch.nn.functional as F
import io
import soundfile as sf

check_audio = FastAPI(title='Audio')

class CheckAudio(nn.Module):
    def __init__(self, num_classes=35):
        super().__init__()
        self.first = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.AdaptiveAvgPool2d((8, 8))
        )

        self.second = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 8 * 8, 128),
            nn.ReLU(),
            nn.Linear(128, 35),
        )

    def forward(self, x):
        x = x.unsqueeze(1)
        x = self.first(x)
        x = self.second(x)
        return x


device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


model = CheckAudio()
model.load_state_dict(torch.load('model_audio (1).pth',map_location=device))
model.to(device)
model.eval()

transform = transforms.MelSpectrogram(
    sample_rate=16000,
    n_mels=64,
)

max_len = 100


labels_1 = {'one': 0,
 'house': 1,
 'off': 2,
 'visual': 3,
 'backward': 4,
 'five': 5,
 'yes': 6,
 'sheila': 7,
 'no': 8,
 'seven': 9,
 'zero': 10,
 'down': 11,
 'left': 12,
 'forward': 13,
 'wow': 14,
 'two': 15,
 'stop': 16,
 'cat': 17,
 'up': 18,
 'nine': 19,
 'right': 20,
 'eight': 21,
 'dog': 22,
 'tree': 23,
 'bird': 24,
 'happy': 25,
 'marvin': 26,
 'go': 27,
 'six': 28,
 'follow': 29,
 'three': 30,
 'four': 31,
 'learn': 32,
 'on': 33,
 'bed': 34}

labels = {inx: label   for inx, label in enumerate(labels_1)}


def change_audio_format(waveform, sample_rate):
    if not isinstance(waveform, torch.Tensor):
        waveform = torch.tensor(waveform)

    if sample_rate != 16000:
        new_sr = transforms.Resample(orig_freq=sample_rate, new_freq=16000)
        waveform = new_sr(waveform)

    spec = transform(waveform)

    if spec.shape[1] > max_len:
        spec = spec[:, :max_len]

    if spec.shape[1] < max_len:
        count_diff = max_len - spec.shape[1]
        spec = F.pad(spec, (0, count_diff))

    return spec


@check_audio.post('/predict/')
async def predict_audio(file: UploadFile = File(...)):
    try:
        data = await file.read()
        if not data:
            raise HTTPException(status_code=400, detail='Файл пуст')

        wf, sr = sf.read(io.BytesIO(data), dtype='float32')
        wf = torch.tensor(wf)

        spec = change_audio_format(wf, sr).unsqueeze(0).to(device)

        with torch.no_grad():
            y_pred = model(spec)
            pred_ind = torch.argmax(y_pred, dim=1).item()
            pred_class = labels[pred_ind]

        return {'Индекс': pred_ind, 'Класс': pred_class}

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))



if __name__ == '__main__':
    uvicorn.run(check_audio, host='127.0.0.1', port=8000)

