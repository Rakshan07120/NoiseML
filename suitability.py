import config

def is_suitable(noise_db):

    return noise_db <= config.STUDY_NOISE_THRESHOLD_DB