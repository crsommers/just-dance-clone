import json
import math
from bisect import bisect_right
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

    def __init__(self, name: str = '', dance_data: dict | None = None):
        self.name = name

        if dance_data is None:
            with open(f'dances/{name}.json', 'r', encoding='utf-8') as file:
                json_obj = json.load(file)[name]
        else:
            json_obj = dance_data

        raw_frames = json_obj.get('frames', [])
        if not isinstance(raw_frames, list) or not raw_frames:
            raise ValueError(f"Dance '{name}' contains no frames.")

        # self.frames: list[dict] = []
        self.absolute_fames: list[dict] = []
        self.frame_end_times: list[int] = []
        total_time_passed = 0
        for frame_index, frame in enumerate(raw_frames):
            if not isinstance(frame, dict):
                raise ValueError(f"Frame {frame_index + 1} in dance '{name}' is malformed.")
            people = frame.get('people', [])
            if not isinstance(people, list):
                raise ValueError(f"Frame {frame_index + 1} in dance '{name}' has malformed people data.")
            if not people:
                keypoints = []
            else:
                keypoints = people[0].get('keypoints') if isinstance(people[0], dict) else None
                if not isinstance(keypoints, list) or not keypoints:
                    raise ValueError(f"Frame {frame_index + 1} in dance '{name}' has no keypoints.")

            duration = frame.get('duration_ms')
            if (
                not isinstance(duration, (int, float))
                or isinstance(duration, bool)
                or not math.isfinite(duration)
                or duration <= 0
            ):
                raise ValueError(f"Frame {frame_index + 1} in dance '{name}' has an invalid duration.")

            total_time_passed += int(duration)
            # self.frames.append({'keypoints': keypoints, 'duration': int(duration)})
            self.absolute_fames.append({
                'keypoints': keypoints,
                'duration': total_time_passed,
            })
            self.frame_end_times.append(total_time_passed)

        self.duration = total_time_passed

    @staticmethod
    def _xy(point: object) -> tuple[float, float] | None:
        if not isinstance(point, (list, tuple)) or len(point) < 2:
            return None
        x, y = point[0], point[1]
        if (
            not isinstance(x, (int, float))
            or isinstance(x, bool)
            or not isinstance(y, (int, float))
            or isinstance(y, bool)
            or not math.isfinite(x)
            or not math.isfinite(y)
        ):
            return None
        return float(x), float(y)

    def difference_at_time(
        self, time: int, other_pose: list[list[float] | None]
    ) -> float | None:
        """Return the mean landmark distance from a pose at the given dance time."""
        if time < 0 or time >= self.duration:
            raise ValueError("Time is out of bounds for the dance duration.")

        frame_index = bisect_right(self.frame_end_times, time)
        current_keypoints = self.absolute_fames[frame_index]['keypoints']
        if frame_index > 0 and current_keypoints:
            previous_frame = self.absolute_fames[frame_index - 1]
            current_frame = self.absolute_fames[frame_index]
            previous_keypoints = previous_frame['keypoints']
            if previous_keypoints:
                elapsed = time - previous_frame['duration']
                frame_duration = current_frame['duration'] - previous_frame['duration']
                t = elapsed / frame_duration
                interpolated_keypoints = []
                for previous, current in zip(previous_keypoints, current_keypoints):
                    previous_xy = self._xy(previous)
                    current_xy = self._xy(current)
                    if previous_xy is None or current_xy is None:
                        interpolated_keypoints.append(None)
                    else:
                        interpolated_keypoints.append([
                            lerp(previous_xy[0], current_xy[0], t),
                            lerp(previous_xy[1], current_xy[1], t),
                        ])
                current_keypoints = interpolated_keypoints

        distances = []
        for target_point, actual_point in zip(current_keypoints, other_pose):
            target_xy = self._xy(target_point)
            actual_xy = self._xy(actual_point)
            if target_xy is not None and actual_xy is not None:
                distances.append(
                    math.hypot(target_xy[0] - actual_xy[0], target_xy[1] - actual_xy[1])
                )
        if not distances:
            return None
        return sum(distances) / len(distances)

    @staticmethod
    def get_dance_score_from_error(error: float, difficulty: float) -> float:
        """Convert an error value to a dance score between -0.25 and 1.0."""
        if error < 0:
            raise ValueError("Error must be non-negative.")
        if difficulty <= 0:
            raise ValueError("Difficulty must be positive.")

        score_floor = 5.5 ** -0.25
        score = log(max(score_floor, 6.5 - difficulty - error)) / Dance.SCORE_NORM_FACTOR
        return min(1.0, max(-0.25, score))
