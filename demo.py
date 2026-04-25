"""Plotting demo for the trajectory generators."""

import matplotlib.pyplot as plt  # Import pyplot after setting the backend.
import numpy as np
from scipy.signal import lfilter  # Use finite-difference filters to estimate derivatives.

from trajectory_generator import MultiAxisTrajectoryGenerator
from trajectory_generator import SingleAxisTrajectoryGenerator


DT = 0.001  # Use a small simulation step so the derivative checks are stable.
TRIM = 20  # Drop the first few samples to remove filter startup transients.


def backward_differences(values, dt):  # Use a five-point backward-difference filter to estimate velocity, acceleration, and jerk.
    velocity = lfilter(np.array([25, -48, 36, -16, 3], dtype=float) / (12.0 * dt), [1.0], values)  
    acceleration = lfilter(np.array([35, -104, 114, -56, 11], dtype=float) / (12.0 * dt**2), [1.0], values) 
    jerk = lfilter(np.array([5, -18, 24, -14, 3], dtype=float) / (2.0 * dt**3), [1.0], values) 
    return velocity, acceleration, jerk 


def sample_single_axis():  # Generate one complete single-axis motion.
    trajectory = SingleAxisTrajectoryGenerator( 
        pos_min=0.0,  # Set the minimum position.
        pos_max=100.0,  # Set the maximum position.
        init_pos=2.0,  # Start near the lower bound.
        limits=[100.0, 500.0, 1000.0],  # Set velocity, acceleration, and jerk limits. Can be only velocity limit if higher orders are not needed.
    )  # Finish the generator setup.

    targets = [100.0, 10.0, 60.0]
    for target in targets:  # Add each target to the queue.
        trajectory.update_target(target)  # Queue the target.

    positions = []
    while trajectory.is_busy() or trajectory.queue_size() > 0:  # Step the generator until it finishes.
        positions.append(trajectory.get_position(DT))  # Advance the motion and save the position.


    positions = np.asarray(positions, dtype=float)  # Convert the list to a NumPy array.
    time = np.arange(len(positions), dtype=float) * DT  # Build the matching time vector.
    velocity, acceleration, jerk = backward_differences(positions, DT)  # Estimate derivatives for checking.

    if len(positions) > TRIM:  # Trim the startup transient once, right before returning the data.
        positions = positions[TRIM:]  # Remove the transient from the position trace.
        time = time[TRIM:]  # Remove the transient from the time vector.
        velocity = velocity[TRIM:]  # Remove the transient from the velocity trace.
        acceleration = acceleration[TRIM:]  # Remove the transient from the acceleration trace.
        jerk = jerk[TRIM:]  # Remove the transient from the jerk trace.

    return {  # Return everything the plots and checks need.
        "trajectory": trajectory,  # Return the generator object.
        "targets": targets,  # Return the queued targets.
        "positions": positions,  # Return the sampled positions.
        "time": time,  # Return the time vector.
        "velocity": velocity,  # Return the estimated velocity.
        "acceleration": acceleration,  # Return the estimated acceleration.
        "jerk": jerk,  # Return the estimated jerk.
        "limits": np.asarray(trajectory.limits, dtype=float),  # Return the configured limits.
    }  # Finish the data dictionary.


def sample_multi_axis():  # Generate one complete multi-axis motion.
    trajectory = MultiAxisTrajectoryGenerator(  # Create the multi-axis generator.
        axis_n=3,  # Use three axes.
        pos_min=[0.0, 0.0, 0.0],  # Set the minimum position on each axis.
        pos_max=[100.0, 100.0, 100.0],  # Set the maximum position on each axis.
        init_pos=[20.0, 50.0, 10.0],  # Start at a valid pose.
        limits=[  # Set per-axis velocity, acceleration, and jerk limits.
            [50.0, 200.0, 1000.0],  # Axis 0 limits.
            [30.0, 120.0, 800.0],  # Axis 1 limits.
            [80.0, 300.0, 1500.0],  # Axis 2 limits.
        ],
    )  # Finish the generator setup.

    targets = [  # Define a simple queue of target poses.
        [80.0, 20.0, 90.0],  # First pose.
        [10.0, 90.0, 40.0],  # Second pose.
        [60.0, 40.0, 70.0],  # Third pose.
    ]  # Finish the target list.
    for target in targets:  # Add each pose to the queue.
        trajectory.update_target(target)  # Queue the pose.

    positions = []  # Store sampled poses here.
    while trajectory.is_busy() or trajectory.queue_size() > 0:  # Step the generator until it finishes.
        positions.append(trajectory.get_position(DT))  # Advance the motion and save the pose.

    positions = np.asarray(positions, dtype=float)  # Convert the list to a NumPy array.
    time = np.arange(len(positions), dtype=float) * DT  # Build the matching time vector.

    velocity = []  # Store per-axis velocity estimates here.
    acceleration = []  # Store per-axis acceleration estimates here.
    jerk = []  # Store per-axis jerk estimates here.
    for axis in range(positions.shape[1]):  # Process each axis independently.
        axis_velocity, axis_acceleration, axis_jerk = backward_differences(positions[:, axis], DT)  # Estimate derivatives.
        velocity.append(axis_velocity)  # Save the axis velocity.
        acceleration.append(axis_acceleration)  # Save the axis acceleration.
        jerk.append(axis_jerk)  # Save the axis jerk.

    velocity = np.column_stack(velocity)  # Stack axis velocities into a matrix.
    acceleration = np.column_stack(acceleration)  # Stack axis accelerations into a matrix.
    jerk = np.column_stack(jerk)  # Stack axis jerks into a matrix.

    if len(positions) > TRIM:  # Trim the startup transient once, right before returning the data.
        positions = positions[TRIM:]  # Remove the transient from the pose trace.
        time = time[TRIM:]  # Remove the transient from the time vector.
        velocity = velocity[TRIM:]  # Remove the transient from the velocity trace.
        acceleration = acceleration[TRIM:]  # Remove the transient from the acceleration trace.
        jerk = jerk[TRIM:]  # Remove the transient from the jerk trace.

    return {  # Return everything the plots and checks need.
        "trajectory": trajectory,  # Return the generator object.
        "targets": targets,  # Return the queued targets.
        "positions": positions,  # Return the sampled poses.
        "time": time,  # Return the time vector.
        "velocity": velocity,  # Return the stacked axis velocities.
        "acceleration": acceleration,  # Return the stacked axis accelerations.
        "jerk": jerk,  # Return the stacked axis jerks.
        "limits": np.asarray(trajectory.limits, dtype=float),  # Return the configured limits.
    }  # Finish the data dictionary.


def check_limits(values, limit, label):  # Check one derivative signal against its limit.
    observed = float(np.max(np.abs(values)))  # Find the largest magnitude in the already-trimmed data.
    passed = observed <= float(limit) * 1.05  # Allow a small numerical margin.
    print(f"{label}: observed={observed:.6f}, limit={float(limit):.6f}, pass={passed}")  # Show the result.
    return passed  # Return the boolean check result.


def plot_single_axis(data):  # Plot the single-axis results.
    figure, axes = plt.subplots(4, 1, figsize=(12, 10), sharex=True)  # Build a four-panel figure.
    time = data["time"]  # Use the already-trimmed time vector.
    positions = data["positions"]  # Use the already-trimmed position trace.
    velocity = data["velocity"]  # Use the already-trimmed velocity trace.
    acceleration = data["acceleration"]  # Use the already-trimmed acceleration trace.
    jerk = data["jerk"]  # Use the already-trimmed jerk trace.

    axes[0].plot(time, positions, color="tab:blue")  # Plot position versus time.
    axes[0].set_ylabel("position")  # Label the y-axis.
    axes[0].set_title("Single-axis trajectory")  # Add a title.
    axes[0].grid(True)  # Show a grid.

    axes[1].plot(time, velocity, color="tab:orange")  # Plot velocity versus time.
    axes[1].axhline(data["limits"][0], linestyle="--", color="tab:red")  # Plot the positive limit.
    axes[1].axhline(-data["limits"][0], linestyle="--", color="tab:red")  # Plot the negative limit.
    axes[1].set_ylabel("velocity")  # Label the y-axis.
    axes[1].grid(True)  # Show a grid.

    axes[2].plot(time, acceleration, color="tab:green")  # Plot acceleration versus time.
    axes[2].axhline(data["limits"][1], linestyle="--", color="tab:red")  # Plot the positive limit.
    axes[2].axhline(-data["limits"][1], linestyle="--", color="tab:red")  # Plot the negative limit.
    axes[2].set_ylabel("acceleration")  # Label the y-axis.
    axes[2].grid(True)  # Show a grid.

    axes[3].plot(time, jerk, color="tab:purple")  # Plot jerk versus time.
    axes[3].axhline(data["limits"][2], linestyle="--", color="tab:red")  # Plot the positive limit.
    axes[3].axhline(-data["limits"][2], linestyle="--", color="tab:red")  # Plot the negative limit.
    axes[3].set_ylabel("jerk")  # Label the y-axis.
    axes[3].set_xlabel("time [s]")  # Label the x-axis.
    axes[3].grid(True)  # Show a grid.

    return figure


def plot_multi_axis(data):  # Plot the multi-axis results.
    figure, axes = plt.subplots(4, 1, figsize=(12, 10), sharex=True)  # Build a four-panel figure.
    colors = ["tab:blue", "tab:orange", "tab:green"]  # Choose a distinct color for each axis.
    time = data["time"]  # Use the already-trimmed time vector.
    positions = data["positions"]  # Use the already-trimmed position trace.
    velocity = data["velocity"]  # Use the already-trimmed velocity trace.
    acceleration = data["acceleration"]  # Use the already-trimmed acceleration trace.
    jerk = data["jerk"]  # Use the already-trimmed jerk trace.

    for axis in range(data["positions"].shape[1]):  # Plot each axis position.
        axes[0].plot(time, positions[:, axis], color=colors[axis], label=f"axis {axis}")  # Plot the trajectory.
    axes[0].set_ylabel("position")  # Label the y-axis.
    axes[0].set_title("Multi-axis trajectory")  # Add a title.
    axes[0].grid(True)  # Show a grid.
    axes[0].legend()  # Show a legend.

    for axis in range(data["velocity"].shape[1]):  # Plot each axis velocity.
        axes[1].plot(time, velocity[:, axis], color=colors[axis], label=f"axis {axis}")  # Plot the velocity.
        axes[1].axhline(data["limits"][axis, 0], linestyle="--", color=colors[axis], alpha=0.5)  # Plot the positive limit.
        axes[1].axhline(-data["limits"][axis, 0], linestyle="--", color=colors[axis], alpha=0.5)  # Plot the negative limit.
    axes[1].set_ylabel("velocity")  # Label the y-axis.
    axes[1].grid(True)  # Show a grid.
    axes[1].legend()  # Show a legend.

    for axis in range(data["acceleration"].shape[1]):  # Plot each axis acceleration.
        axes[2].plot(time, acceleration[:, axis], color=colors[axis], label=f"axis {axis}")  # Plot the acceleration.
        axes[2].axhline(data["limits"][axis, 1], linestyle="--", color=colors[axis], alpha=0.5)  # Plot the positive limit.
        axes[2].axhline(-data["limits"][axis, 1], linestyle="--", color=colors[axis], alpha=0.5)  # Plot the negative limit.
    axes[2].set_ylabel("acceleration")  # Label the y-axis.
    axes[2].grid(True)  # Show a grid.
    axes[2].legend()  # Show a legend.

    for axis in range(data["jerk"].shape[1]):  # Plot each axis jerk.
        axes[3].plot(time, jerk[:, axis], color=colors[axis], label=f"axis {axis}")  # Plot the jerk.
        axes[3].axhline(data["limits"][axis, 2], linestyle="--", color=colors[axis], alpha=0.5)  # Plot the positive limit.
        axes[3].axhline(-data["limits"][axis, 2], linestyle="--", color=colors[axis], alpha=0.5)  # Plot the negative limit.
    axes[3].set_ylabel("jerk")  # Label the y-axis.
    axes[3].set_xlabel("time [s]")  # Label the x-axis.
    axes[3].grid(True)  # Show a grid.
    axes[3].legend()  # Show a legend.

    return figure


def main():  # Run the demo end to end.

    single = sample_single_axis()  # Sample the single-axis motion.
    multi = sample_multi_axis()  # Sample the multi-axis motion.

    print("Single-axis checks:")  # Label the single-axis checks.
    single_ok = True  # Track whether all single-axis checks pass.
    single_ok &= check_limits(single["velocity"], single["limits"][0], "velocity")  # Check velocity.
    single_ok &= check_limits(single["acceleration"], single["limits"][1], "acceleration")  # Check acceleration.
    single_ok &= check_limits(single["jerk"], single["limits"][2], "jerk")  # Check jerk.
    print(f"Single-axis final position: {single['positions'][-1]:.6f}")  # Print the final position.

    print("Multi-axis checks:")  # Label the multi-axis checks.
    multi_ok = True  # Track whether all multi-axis checks pass.
    for axis in range(multi["limits"].shape[0]):  # Check each axis independently.
        multi_ok &= check_limits(multi["velocity"][:, axis], multi["limits"][axis, 0], f"axis {axis} velocity")  # Check velocity.
        multi_ok &= check_limits(multi["acceleration"][:, axis], multi["limits"][axis, 1], f"axis {axis} acceleration")  # Check acceleration.
        multi_ok &= check_limits(multi["jerk"][:, axis], multi["limits"][axis, 2], f"axis {axis} jerk")  # Check jerk.
    print(f"Multi-axis final pose: {multi['positions'][-1]}")  # Print the final pose.

    plot_single_axis(single)  # Show the single-axis plot.
    plot_multi_axis(multi)  # Show the multi-axis plot.

    plt.show()  # Display both figures on screen.





if __name__ == "__main__":  # Run the demo only when executed directly.
    main()  # Start the demo.
