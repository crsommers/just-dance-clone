import json
from math import log

def lerp(a, b, t):
    """Linearly interpolate between a and b by t."""
    return a + (b - a) * t

def clamp(value, min_value, max_value):
    """Clamp value between min_value and max_value."""
    return max(min_value, min(value, max_value))

def smoothstep(edge0, edge1, x):
    """Perform smoothstep interpolation between edge0 and edge1."""
    t = clamp((x - edge0) / (edge1 - edge0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)

class Dance:
    SCORE_NORM_FACTOR = log(5.5)

    def __init__(self, name: str = ''):
        self.name = name

        with open(f'dances/{name}.json', 'r') as file:
            json_obj = json.load(file)[name]

        raw_frames = json_obj.get('frames', [])

        self.frames: list[dict] = []
        self.absolute_fames: list[dict] = []
        self.frames_lerped_by_ms: list[dict] = []


        total_time_passed = 0
        for frame in raw_frames:
            people = frame.get('people', [])

            if not people:
                raise ValueError(f"Couldn't get person 1 in dance '{name}'")

            total_time_passed += frame['duration_ms']
            self.frames.append({
                'keypoints': people[0]['keypoints'],
                'duration': frame['duration_ms']
            })
            self.absolute_fames.append({
                'keypoints': people[0]['keypoints'],
                'duration': total_time_passed
            })
        for i in range(total_time_passed):
            # Find the current frame and the next frame based on the time
            current_frame = None
            next_frame = None
            for j in range(len(self.absolute_fames)):
                if self.absolute_fames[j]['duration'] > i:
                    current_frame = self.absolute_fames[j - 1] if j > 0 else self.absolute_fames[0]
                    next_frame = self.absolute_fames[j]
                    break

            if current_frame is None or next_frame is None:
                continue

            # Calculate the interpolation factor (t) based on the time within the current frame
            frame_duration = next_frame['duration'] - current_frame['duration']
            time_into_frame = i - current_frame['duration']
            t = time_into_frame / frame_duration if frame_duration > 0 else 0

            # Interpolate keypoints between the current and next frames
            interpolated_keypoints = []
            for k in range(len(current_frame['keypoints'])):
                x1, y1, c1 = current_frame['keypoints'][k]
                x2, y2, c2 = next_frame['keypoints'][k]

                x_interp = lerp(x1, x2, t)
                y_interp = lerp(y1, y2, t)
                c_interp = lerp(c1, c2, t)

                interpolated_keypoints.append([x_interp, y_interp, c_interp])

            self.frames_lerped_by_ms.append({
                'keypoints': interpolated_keypoints,
                'duration': 1  # Each entry represents 1 ms
            })
            
            ### TODO: write generated dance to a LERPED_DANCE.json
            with open(f'dances/{name}_LERPED.json', 'w') as f:
                json.dump({name: {'frames': self.frames_lerped_by_ms}}, f, indent=4)

        # Total dance duration in milliseconds
        self.duration = total_time_passed

        def difference_at_time(self, time: int, other_pose: list[dict]) -> float:
            """Calculate the difference between this dance and another pose at a specific time."""
            if time < 0 or time >= self.duration:
                raise ValueError("Time is out of bounds for the dance duration.")

            # Get the keypoints for this dance at the specified time
            current_frame = self.frames_lerped_by_ms[time]
            current_keypoints = current_frame['keypoints']

            # Calculate the difference between the current keypoints and the other pose
            total_difference = 0.0
            for kp1, kp2 in zip(current_keypoints, other_pose):
                x1, y1, c1 = kp1
                x2, y2, c2 = kp2
                total_difference += ((x1 - x2) ** 2 + (y1 - y2) ** 2) ** 0.5  # Euclidean distance

            return total_difference

    @staticmethod
    def get_dance_score_from_error(error: float, difficulty: float) -> float:
        """Convert an error value to a dance score based on difficulty. Output ranges between -0.25 and 1.0."""
        if error < 0:
            raise ValueError("Error must be non-negative.")
        if difficulty <= 0:
            raise ValueError("Difficulty must be positive.")

        # Example scoring function: score decreases with error and increases with difficulty
        score = max(-.25, log(6.5 - difficulty - abs(error))) / __class__.SCORE_NORM_FACTOR
        return score
