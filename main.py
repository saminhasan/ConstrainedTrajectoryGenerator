from trajectory_generator import MultiAxisTrajectoryGenerator  # Import the clean multi-axis API.
from trajectory_generator import SingleAxisTrajectoryGenerator  # Import the clean single-axis API.


def run_single_axis_example():  # Run a simple one-axis example.
	trajectory = SingleAxisTrajectoryGenerator(  # Create the trajectory object.
		pos_min=0.0,  # Set the minimum allowed position.
		pos_max=100.0,  # Set the maximum allowed position.
		init_pos=2.0,  # Start from any valid position.
		limits=[100.0, 500.0, 1000.0],  # Set velocity, acceleration, and jerk limits. from motor specs or tuning results.
	) 

	trajectory.update_target(100.0)  # Queue the first target.
	trajectory.update_target(10.0)  # Queue the second target.
	trajectory.update_target(60.0)  # Queue the third target.

	dt = 0.001  # choose the sampling period in s.
	samples = []  # Store the generated positions here.

	for index in range(50000):  # Step the generator many times.
		position = trajectory.get_position(dt)  # Advance the motion and get the new position.
		samples.append(position)  # Save the position for later.

		print(f"step={index:06d} position={position:.6f} state={trajectory.state()}")  # Show a live status line.

		if not trajectory.is_busy():  # Stop when the queue is empty and the move is finished.
			break  # Leave the loop immediately.

	print("Single-axis example finished.")  # Tell the user the example is done.
	print(f"Final position: {samples[-1]:.6f}")  # Print the last position.
	print(f"Samples: {len(samples)}")  # Print how many samples were generated.


def run_multi_axis_example():  # Run a simple multi-axis example.
	trajectory = MultiAxisTrajectoryGenerator(  # Create the trajectory object.
		axis_n=3,  # Use three axes.
		pos_min=[0.0, 0.0, 0.0],  # Set the minimum pose for each axis.
		pos_max=[100.0, 100.0, 100.0],  # Set the maximum pose for each axis.
		init_pos=[20.0, 50.0, 10.0],  # Start at a valid pose.
		limits=[  # Set motion limits for each axis.
			[50.0, 200.0, 1000.0],  # Axis 0 limits.
			[30.0, 120.0, 800.0],  # Axis 1 limits.
			[80.0, 300.0, 1500.0],  # Axis 2 limits.
		],
	)  # Finish the generator setup.

	trajectory.update_target([80.0, 20.0, 90.0])  # Queue the first pose.
	trajectory.update_target([10.0, 90.0, 40.0])  # Queue the second pose.
	trajectory.update_target([60.0, 40.0, 70.0])  # Queue the third pose.

	dt = 0.001  # Choose the simulation time step in seconds.
	samples = []  # Store the generated poses here.

	for index in range(100000):  # Step the generator many times.
		pose = trajectory.get_position(dt)  # Advance the motion and get the new pose.
		samples.append(pose)  # Save the pose for later.

		print(f"step={index:06d} pose={pose} state={trajectory.state()}")  # Show a live status line.

		if not trajectory.is_busy():  # Stop when the queue is empty and the move is finished.
			break  # Leave the loop immediately.

	print("Multi-axis example finished.")  # Tell the user the example is done.
	print(f"Final pose: {samples[-1]}")  # Print the last pose.
	print(f"Samples: {len(samples)}")  # Print how many samples were generated.


def main():  # Define the script entry point.
	run_single_axis_example()  # Run the easiest example by default.
	run_multi_axis_example()  # Uncomment this line if you want the multi-axis example instead.


if __name__ == "__main__":  # Run only when this file is executed directly.
	main()  # Start the demo.
