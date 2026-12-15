"""Bound CPU inference inside the process that also services ROS and video."""
import os


def bounded_prediction_threads(_predictor=None):
    import torch
    limit=max(1,min(4,int(os.getenv('NARA_DETECTOR_THREADS','1'))))
    if torch.get_num_threads()!=limit:torch.set_num_threads(limit)


def configure_detector(model):
    # select_device resets OMP_NUM_THREADS during first predict. The documented
    # callback runs after setup, so the limit also applies to the first batch.
    model.add_callback('on_predict_start',bounded_prediction_threads)
    bounded_prediction_threads()
    return model
