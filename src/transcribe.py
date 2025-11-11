 # Основной исполняемый модуль, в котором реализован конвейер обработки аудиофайла: от загрузки WAV до экспорта MusicXML
import argparse
import numpy as np
import librosa

from utils import (
    load_and_preprocess,
    estimate_tempo_quarter_length,
    track_f0_pyin,
    group_segments_by_pitch,
    events_to_score,
)

# Основная функция конвертации WAV в MusicXML
def wav_to_musicxml(input_wav: str, output_xml: str):
    y, sr = load_and_preprocess(input_wav)

    tempo_bpm, qlen_sec = estimate_tempo_quarter_length(y, sr)

    f0, voiced_flag, voiced_prob, hop = track_f0_pyin(y, sr)
    midi = librosa.hz_to_midi(f0)

    # сглаживание по времени (медианное)
    try:
       from scipy.signal import medfilt
       midi_sm = midi.copy()

        # найдём валидные (не NaN) кадры
       valid = np.isfinite(midi_sm)

       if valid.any():
            # заполним временно NaN линейной интерполяцией по времени
            t = np.arange(len(midi_sm))
            midi_filled = np.interp(t, t[valid], midi_sm[valid])

            # медианный фильтр по окну 5 кадров (можно 3 или 7)
            midi_filled = medfilt(midi_filled, kernel_size=5)

            # округлим до ближайшего полутона
            midi_filled = np.round(midi_filled)

            # вернём NaN на их места — они нам нужны как «тишина»
            midi_sm = np.where(valid, midi_filled, np.nan)

            midi = midi_sm
    except Exception as e:
              print(f"[WARN] Не удалось сгладить контур: {e}")
              

    # Фильтруем шумовые кадры по вероятности озвученности 
    voiced_mask = voiced_prob > 0.5
    midi = np.where(voiced_mask, midi, np.nan)
    voiced_flag = voiced_mask


    # fallback на YIN, если pYIN не справился
    if np.all(np.isnan(midi)):
        f0_yin = librosa.yin(y, fmin=librosa.note_to_hz('C2'),
                             fmax=librosa.note_to_hz('C7'), sr=sr)
        voiced_flag = np.isfinite(f0_yin)
        midi = librosa.hz_to_midi(f0_yin)
        hop = 512  # у yin шаг другой; точное значение не критично для базового случая

    events = group_segments_by_pitch(
        midi_series=midi,
        voiced=voiced_flag,
        hop_length=hop,
        sr=sr,
        qlen_sec=qlen_sec,
        min_note_sec=0.08,
        min_silence_sec=0.12,
    )

    score = events_to_score(events, tempo_bpm=tempo_bpm)
    score.write('musicxml', fp=output_xml)
    print(f"Готово: {output_xml}   | Темп: ~{tempo_bpm:.1f} BPM | Событий: {len(events)}")


def main():
    parser = argparse.ArgumentParser(description="WAV → MusicXML (монофония)")
    parser.add_argument("input_wav", help="Путь к входному WAV (моно/стерео)")
    parser.add_argument("-o", "--output", default="output.musicxml",
                        help="Выходной MusicXML (по умолчанию output.musicxml)")
    args = parser.parse_args()
    wav_to_musicxml(args.input_wav, args.output)


if __name__ == "__main__":
    main()
