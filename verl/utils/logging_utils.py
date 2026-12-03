import logging

def setup_logging():
    """
    Configures the root logger for the application.
    
    This function sets the logging level to INFO and defines a simple
    log format that includes the time (hour:minute) and the message.
    """
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(message)s',
        datefmt='%H:%M',
    ) 