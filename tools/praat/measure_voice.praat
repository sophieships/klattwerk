form: "klattwerk Praat oracle v1"
    sentence: "WAV path", ""
    positive: "Pitch floor (Hz)", "50"
    positive: "Pitch ceiling (Hz)", "500"
    positive: "Formant ceiling (Hz)", "5500"
endform

sound = Read from file: wav_path$
pitch = To Pitch: 0.0, pitch_floor, pitch_ceiling
f0 = Get mean: 0.0, 0.0, "Hertz"

selectObject: sound
formants = To Formant (burg): 0.0, 5.0, formant_ceiling, 0.025, 50.0
f1 = Get mean: 1, 0.0, 0.0, "Hertz"
f2 = Get mean: 2, 0.0, 0.0, "Hertz"
f3 = Get mean: 3, 0.0, 0.0, "Hertz"
f4 = Get mean: 4, 0.0, 0.0, "Hertz"
f5 = Get mean: 5, 0.0, 0.0, "Hertz"

writeInfoLine: "KLATTWERK_ORACLE_V1", tab$, f0, tab$, f1, tab$, f2, tab$, f3, tab$, f4, tab$, f5
