from pynwb import NWBHDF5IO
import matplotlib.pyplot as plt
import numpy as np
with NWBHDF5IO("data/000128/sub-Jenkins/sub-Jenkins_ses-full_desc-train_behavior+ecephys.nwb", mode="r") as io:
    nwbfile = io.read()

    print(nwbfile.session_description)
    print(nwbfile.identifier)
    print(nwbfile.subject)
    print(nwbfile.processing.keys())

    units = nwbfile.units
    print(len(units))
    print(units.colnames)
    print(units.id[:5])
    spike_times = units["spike_times"][0]
    print(len(spike_times))
    print(spike_times[:10])

    spike_trains = []
    for i in range(10):
        spike_time = units["spike_times"][i]
        filtered = spike_time[(spike_time>=0) & (spike_time<10)]
        spike_trains.append(filtered)

    plt.eventplot(spike_trains, linelengths=0.7, linewidths=0.8)    
    plt.xlabel("Time (s)")
    plt.ylabel("Unit index")
    plt.title("Neural Spike Raster")
    plt.xlim(0, 10)

    behavior = nwbfile.processing["behavior"]
    print(behavior.data_interfaces.keys())

    hand_pos = behavior["hand_pos"]
    hand_vel = behavior["hand_vel"]

    timestamps = hand_vel.timestamps[:5000]
    intervals = np.diff(timestamps)
    sampling_frequency = 1 / (intervals.sum()/len(intervals))

    positions = hand_pos.data[:5000]
    x_pos = positions[:, 0]
    y_pos = positions[:, 1]

    velocities = hand_vel.data[:5000]
    x_vel = velocities[:,0]
    y_vel = velocities[:,1]

    plt.figure()
    plt.plot(x_pos, y_pos)
    plt.axis("equal")
    plt.xlabel("X position (mm)")
    plt.ylabel("Y position (mm)")
    plt.title("Hand Trajectory")

    trials = nwbfile.trials
    trial = trials[0].iloc[0]   
    target_on_time = trial["target_on_time"]
    go_cue_time = trial["go_cue_time"]
    move_onset_time = trial["move_onset_time"]

    
    plt.figure()
    plt.plot(timestamps, x_vel, label="vx")
    plt.plot(timestamps, y_vel, label="vy")
    plt.axvline(x=target_on_time, color="green", linestyle="--", label="Target on")
    plt.axvline(x=go_cue_time, color="blue", linestyle="--", label="Go cue time")
    plt.axvline(x=move_onset_time, color="red", linestyle="--", label="Move onset time")
    plt.xlim(trial["start_time"], trial["stop_time"])
    plt.xlabel("Time (s)")
    plt.ylabel("Velocity (mm/s)")
    plt.title("Hand Velocity Over Time")
    plt.legend()
    plt.show()
    

    fig, (ax1, ax2) = plt.subplots(2, 1, sharex=True, figsize=(12, 8))

    trial_spike_trains = []
    for i in range(len(units)):
        spike_time = units["spike_times"][i]
        filtered = spike_time[(spike_time>=trial["start_time"]) & (spike_time<trial["stop_time"])]
        trial_spike_trains.append(filtered)

    ax1.eventplot(trial_spike_trains, linelengths=0.7, linewidths=0.8)
    ax1.set_ylabel("Unit Indices")
    ax2.plot(timestamps, x_vel, label="vx")
    ax2.plot(timestamps, y_vel, label="vy")
    for ax in (ax1, ax2):
        ax.axvline(x=target_on_time, color="green", linestyle="--", label="Target on")
        ax.axvline(x=go_cue_time, color="blue", linestyle="--", label="Go cue time")
        ax.axvline(x=move_onset_time, color="red", linestyle="--", label="Move onset time")
    ax2.set_ylabel("Velocity")
    ax2.set_xlabel("Time")
    ax2.set_xlim(trial["start_time"], trial["stop_time"])
    ax2.legend()
    fig.tight_layout()


    print(len(trials))
    print(trials.colnames)
    print(trials[:3].to_string())
    
    tests = ["split", "success", "heldout"]
    for test in tests:
        if test == "heldout":
            labels, counts = np.unique(units[test][:], return_counts=True)
        else:
            labels, counts = np.unique(trials[test][:], return_counts=True)
        print(f"\n{test}:")
        for label, count in zip(labels, counts):
            print(f"{label}: {count}")
            
    print(units["obs_intervals"][0])

    

    print(np.array_equal(hand_pos.timestamps, hand_vel.timestamps))
    intervals = np.diff(hand_vel.timestamps)
    print(f"Max interval diff: {np.max(intervals)}")
    print(f"Min interval diff: {np.min(intervals)}")
    count=0
    for interval in intervals:
        if(interval >= 0.0015):
            count+=1
    print(count)

    plt.show()