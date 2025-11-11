# Вспомогательный модуль, содержащий функции для извлечения частоты, определения темпа, квантования длительностей и построения нотной структуры
from dataclasses import dataclass
from typing import List, Optional, Tuple
import numpy as np
import librosa
import music21 as m21


@dataclass
# Музыкальное событие: нота или пауза в четвертях
class Event:
    pitch_midi: Optional[int]  # None = пауза
    qlen: float                # длительность в четвертях

# Загрузка WAV, моно, обрезка тишины, нормализация уровня
def load_and_preprocess(path: str, sr: Optional[int] = None, trim_db: float = 30.0) -> Tuple[np.ndarray, int]:
    y, sr = librosa.load(path, sr=sr, mono=True)
    y, _ = librosa.effects.trim(y, top_db=trim_db)
    if np.max(np.abs(y)) > 0:
        y = y / np.max(np.abs(y))
    return y, sr

# Оценка темпа (BPM) и длительности четверти (сек)
def estimate_tempo_quarter_length(y: np.ndarray, sr: int) -> Tuple[float, float]:
    try:
        oenv = librosa.onset.onset_strength(y=y, sr=sr)
        from librosa.feature.rhythm import tempo as lr_tempo
        tempo = float(lr_tempo(onset_envelope=oenv, sr=sr, aggregate=np.median)[0])
    except Exception:
        tempo = 100.0
    if not np.isfinite(tempo) or tempo < 40 or tempo > 220:
        tempo = 100.0
    return tempo, 60.0 / tempo

# Извлечение f0 алгоритмом pYIN
def track_f0_pyin(y: np.ndarray, sr: int, hop_length: int = 512, fmin_note: str = 'C2', fmax_note: str = 'C7'):
    fmin = librosa.note_to_hz(fmin_note)
    fmax = librosa.note_to_hz(fmax_note)
    f0, voiced_flag, voiced_prob = librosa.pyin(
        y, fmin=fmin, fmax=fmax, sr=sr, frame_length=2048, hop_length=hop_length, center=True
    )
    # устраняем внезапные скачки > 12 полутонов между соседними кадрами 
    midi = librosa.hz_to_midi(f0)
    for i in range(1, len(midi)):
        if np.isfinite(midi[i]) and np.isfinite(midi[i-1]) and abs(midi[i] - midi[i-1]) > 12:
           f0[i] = np.nan
    return f0, voiced_flag, voiced_prob, hop_length

# Квантизация длительности в четвертях 
def _quantize_duration_to_quarters(q: float) -> float:
    base = np.array([4.0, 2.0, 1.0, 0.5, 0.25, 0.125])
    dotted = base * 1.5
    triplets = base * (2.0/3.0)
    candidates = np.concatenate([base, dotted, triplets])
    val = float(candidates[np.argmin(np.abs(candidates - q))])
    return max(val, 0.125)

# Группировка кадров в ноты и паузы с последующим склеиванием одинаковых подряд
def group_segments_by_pitch(midi_series: np.ndarray,
                            voiced: np.ndarray,
                            hop_length: int,
                            sr: int,
                            qlen_sec: float,
                            min_note_sec: float = 0.08,
                            min_silence_sec: float = 0.06) -> List[Event]:
    events: List[Event] = []
    frame_dur = hop_length / sr
    i, n = 0, len(midi_series)

    def flush_note(start_idx: int, end_idx: int, pitch_vals: List[float]):
        dur_sec = (end_idx - start_idx) * frame_dur
        if dur_sec < min_note_sec:
            return
        med_pitch = np.nanmedian(pitch_vals)
        if not np.isfinite(med_pitch):
            return
        pitch_midi = int(np.round(med_pitch))
        qlen_q = _quantize_duration_to_quarters(dur_sec / qlen_sec)
        events.append(Event(pitch_midi=pitch_midi, qlen=qlen_q))

    def flush_rest(start_idx: int, end_idx: int):
        dur_sec = (end_idx - start_idx) * frame_dur
        if dur_sec < min_silence_sec:
            return
        qlen_q = _quantize_duration_to_quarters(dur_sec / qlen_sec)
        events.append(Event(pitch_midi=None, qlen=qlen_q))

    while i < n:
        if voiced[i]:
            start, pitches = i, [midi_series[i]]
            i += 1
            while i < n and voiced[i]:
                pitches.append(midi_series[i])
                i += 1
            flush_note(start, i, pitches)
        else:
            start = i
            i += 1
            while i < n and not voiced[i]:
                i += 1
            flush_rest(start, i)

    merged: List[Event] = []
    for ev in events:
        if merged and ev.pitch_midi is not None and merged[-1].pitch_midi == ev.pitch_midi:
            merged[-1].qlen += ev.qlen
        else:
            merged.append(ev)
    return merged

# Преобразование событий в партитуру music21 и экспортируемый Score
def events_to_score(events: List[Event], tempo_bpm: float) -> m21.stream.Score:
    score = m21.stream.Score()
    part = m21.stream.Part()
    part.insert(0, m21.tempo.MetronomeMark(number=tempo_bpm))
    for ev in events:
        if ev.pitch_midi is None:
            n = m21.note.Rest(quarterLength=ev.qlen)
        else:
            n = m21.note.Note(m21.pitch.Pitch(midi=ev.pitch_midi))
            n.quarterLength = ev.qlen
        part.append(n)
    score.insert(0, part)
    try:
        k = score.analyze('key')
        score.insert(0, k)
    except Exception:
        pass
    return score
