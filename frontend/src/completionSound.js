// Unlock browser audio from the Extract button's user gesture.
export function prepareCompletionSound() {
  const AudioContext = window.AudioContext || window.webkitAudioContext;
  if (!AudioContext) return null;
  let context;
  try {
    context = new AudioContext();
    context.resume().catch(() => {});
    return context;
  } catch {
    context?.close().catch(() => {});
    return null;
  }
}

export function finishCompletionSound(context, success) {
  if (!context) return;
  const close = () => context.close().catch(() => {});
  if (!success || context.state !== 'running') {
    close();
    return;
  }

  try {
    const start = context.currentTime + 0.02;
    const notes = [523.25, 659.25, 783.99, 1046.5];
    notes.forEach((frequency, index) => {
      const time = start + index * 0.13;
      const decay = index === notes.length - 1 ? 0.48 : 0.33;
      const fundamental = context.createOscillator();
      const overtone = context.createOscillator();
      const overtoneGain = context.createGain();
      const envelope = context.createGain();

      fundamental.frequency.value = frequency;
      overtone.frequency.value = frequency * 2;
      overtoneGain.gain.value = 0.14;
      envelope.gain.setValueAtTime(0.001, time);
      envelope.gain.exponentialRampToValueAtTime(0.10, time + 0.032);
      envelope.gain.exponentialRampToValueAtTime(0.001, time + decay);
      fundamental.connect(envelope);
      overtone.connect(overtoneGain).connect(envelope);
      envelope.connect(context.destination);
      if (index === notes.length - 1) fundamental.onended = close;
      for (const tone of [fundamental, overtone]) {
        tone.start(time);
        tone.stop(time + decay + 0.01);
      }
    });
  } catch {
    close();
  }
}
