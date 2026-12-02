import functools

from npc_sessions_cache.plots.audio import plot_microphone_response, plot_audio_waveforms as _plot_audio_waveforms
from npc_sessions_cache.plots.nidaq_offset import plot_nidaq_aud_latency
plot_audio_target_waveforms = functools.partial(_plot_audio_waveforms, target_stim=True)
plot_audio_nontarget_waveforms = functools.partial(_plot_audio_waveforms, target_stim=False)

instructions = {
    plot_microphone_response: """
    - all values should be similar and far from zero (40 - 60 mV typical)
    - all values below 10 mV indicates an issue with the speaker signal recording or sync-alignment
    - a step change in values indicates an issue with the amplifier
    - signal is NI-DAQ ch1 (the analog signal driving the speaker), not the microphone
    """,
    plot_audio_target_waveforms: """
    - up to 5 trials per block, overlaid: the sound should start at 0 ms in every trial
    - sound before 0, or a constant shift in all trials, indicates a timing offset between NI-DAQ and sync
    - one trial that differs from the rest is an outlier for that trial only
    - 'no NI-DAQ data' means the ephys recording didn't cover those trials
    """,
    plot_audio_nontarget_waveforms: """
    - see audio_target_waveforms
    """,
    plot_nidaq_aud_latency: """
    - only for sessions before 2023-08-31, where aud stim times come from the NI-DAQ
    - median latency (blue) should be inside the green band (the value for the session's hardware/software era)
    - a constant shift (red title) suggests the NI-DAQ analog data are offset from its barcodes: aud stim times would be off by the same amount
    - grey points: trials with no NI-DAQ onset (e.g. ephys stopped early), which use the frame time
    """,
}
