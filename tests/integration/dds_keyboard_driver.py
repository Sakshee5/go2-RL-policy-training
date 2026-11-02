"""Drive the real Pygame keyboard handler from PTY lines in DDS smoke tests."""
import os
import sys

import pygame

from dog_training_deploy.cli.keyboard_command import KeyboardCommandSource
from dog_training_deploy.cli.locomotion_controller import main, parse_args


def run():
    args = parse_args()
    if args.hardware or args.interface != 'lo' or not 1 <= args.domain_id <= 230:
        raise ValueError('Integration driver requires loopback and an isolated simulation domain')
    original = KeyboardCommandSource.drain_events
    os.set_blocking(sys.stdin.fileno(), False)
    pending = bytearray()

    def drain_events(source):
        try:
            pending.extend(os.read(sys.stdin.fileno(), 4096))
        except BlockingIOError:
            pass
        while b'\n' in pending:
            line, _, rest = pending.partition(b'\n')
            pending[:] = rest
            key, direction = line.decode().strip().split()
            if key not in {'w', 'm'} or direction not in {'down', 'up'}:
                raise ValueError('Unsupported integration key event')
            kind = pygame.KEYDOWN if direction == 'down' else pygame.KEYUP
            pygame.event.post(pygame.event.Event(kind, key=pygame.key.key_code(key), repeat=False))
            print(f'[input] {key} {direction}', flush=True)
        events = original(source)
        command = tuple(source.snapshot().tolist())
        if command != getattr(source, '_test_last_command', None):
            print(f'[input] command={command}', flush=True)
            source._test_last_command = command
        return events

    KeyboardCommandSource.drain_events = drain_events
    return main()


if __name__ == '__main__':
    raise SystemExit(run())
