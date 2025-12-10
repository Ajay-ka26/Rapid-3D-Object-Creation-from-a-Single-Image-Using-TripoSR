import socket
import time

def wait_for_server(host, port):
    while True:
        try:
            with socket.create_connection((host, port), timeout=2):
                print("Server is up!")
                breakw
        except (OSError, ConnectionRefusedError):
            print("Waiting for server...")
            time.sleep(2)

wait_for_server("127.0.0.1", 7860)