"""
Run an opt-in native RoboKudo analysis engine with ROS and perception viewers.
"""

from __future__ import annotations

# %% Imports

import argparse
import logging
import signal
import sys
from contextlib import ExitStack
from enum import StrEnum
from threading import Event, Thread

import rclpy
from cramph.data_types import LifeCycleValue
from cramph.visualization import RvizVisualization
from rclpy.executors import SingleThreadedExecutor
from rclpy.signals import SignalHandlerOptions
from rclpy.utilities import remove_ros_args
from semantic_digital_twin.adapters.ros.node_registry import ROSNodeRegistry
from semantic_digital_twin.adapters.ros.world_fetcher import (
    find_world_fetcher_service,
    join_shared_world,
)
from semantic_digital_twin.adapters.ros.world_synchronizer import WorldSynchronizer
from semantic_digital_twin.world import World
from typing_extensions import TYPE_CHECKING

from robokudo.defs import LOGGING_IDENTIFIER_MAIN_EXECUTABLE, PACKAGE_NAME
from robokudo.statechart.runner import StatechartRunner
from robokudo.statechart.visualization import PerceptionVisualizationContext
from robokudo.utils.logging_configuration import configure_logging
from robokudo.utils.module_loader import ModuleLoader
from robokudo.vis.statechart_viewers import RosImageOutputs, StatechartViewers

if TYPE_CHECKING:
    from types import FrameType

# %% Command-line options


class MainOption(StrEnum):
    """
    Native command options using RoboKudo's underscore-prefixed syntax.
    """

    ENGINE = "_ae"
    PACKAGE = "_ros_pkg"
    HEADLESS = "_headless"
    NO_OPEN3D = "_no3d"
    NODE_SUFFIX = "_nodesuffix"
    TICK_RATE = "_tickrate"
    WORLD_DISCOVERY_TIMEOUT = "_world_discovery_timeout"
    WORLD_FETCH_TIMEOUT = "_world_fetch_timeout"
    DEBUG = "_debugmode"
    CONTINUOUS = "_continuous"
    MANUAL = "_manual"
    ONCE = "_once"
    GRAPH = "_graph"


def parse_options(*, arguments: list[str]) -> argparse.Namespace:
    """
    Parse runner options after ROS arguments have been removed.
    """
    parser = argparse.ArgumentParser(prefix_chars="_", description=__doc__)
    parser.add_argument(MainOption.ENGINE, default="statechart_rgbd_demo")
    parser.add_argument(MainOption.PACKAGE, default=PACKAGE_NAME)
    parser.add_argument(MainOption.HEADLESS, action="store_true")
    parser.add_argument(MainOption.NO_OPEN3D, action="store_true")
    parser.add_argument(MainOption.NODE_SUFFIX, default="")
    parser.add_argument(MainOption.TICK_RATE, type=float, default=5.0)
    parser.add_argument(MainOption.WORLD_DISCOVERY_TIMEOUT, type=float, default=2.0)
    parser.add_argument(MainOption.WORLD_FETCH_TIMEOUT, type=float, default=300.0)
    parser.add_argument(MainOption.DEBUG, action="store_true")
    run_policy = parser.add_mutually_exclusive_group()
    run_policy.add_argument(
        MainOption.CONTINUOUS,
        action="store_true",
        default=True,
        help="Keep processing new frames automatically (default).",
    )
    run_policy.add_argument(
        MainOption.MANUAL,
        dest=MainOption.CONTINUOUS.lstrip("_"),
        action="store_false",
        help="Process one frame, then wait for Space to run again.",
    )
    run_policy.add_argument(
        MainOption.ONCE, action="store_true", help="Process one frame and exit."
    )
    parser.add_argument(MainOption.GRAPH, action="store_true")
    options = parser.parse_args(arguments)
    if not 0 < options.tickrate < float("inf"):
        parser.error(f"{MainOption.TICK_RATE} requires a finite positive frequency")
    return options


# %% ROS and executor lifecycle


def main() -> int:
    """
    Run the selected engine until shutdown or a requested single run ends.
    """
    options = parse_options(arguments=remove_ros_args(args=sys.argv)[1:])
    settings_path = ModuleLoader.get_module_path(module_name=PACKAGE_NAME)
    configure_logging(
        logging_config_file_name=str(settings_path / "logging_levels.yaml")
    )
    logger = logging.getLogger(LOGGING_IDENTIFIER_MAIN_EXECUTABLE)
    requested_stop = Event()

    def request_stop(signal_number: int, frame: FrameType | None) -> None:
        """
        Wake the runner so cleanup happens before the ROS context is shut down.
        """
        requested_stop.set()

    with ExitStack() as cleanup:
        for signal_number in (signal.SIGINT, signal.SIGTERM):
            previous_handler = signal.signal(signal_number, request_stop)
            cleanup.callback(signal.signal, signal_number, previous_handler)
        rclpy.init(args=sys.argv, signal_handler_options=SignalHandlerOptions.NO)
        cleanup.callback(rclpy.try_shutdown)
        node = rclpy.create_node(PACKAGE_NAME + options.nodesuffix)
        cleanup.callback(node.destroy_node)
        if options.debugmode:
            node.get_logger().set_level(rclpy.logging.LoggingSeverity.DEBUG)
            logger.setLevel(logging.DEBUG)
        registry = ROSNodeRegistry()
        registry.register(node=node)
        cleanup.callback(registry.clear, expected_node=node)
        ros_executor = SingleThreadedExecutor(context=node.context)
        ros_executor.add_node(node)
        worker = Thread(target=ros_executor.spin, daemon=True)
        worker.start()
        cleanup.callback(worker.join)
        cleanup.callback(ros_executor.shutdown)

        shared_world = find_world_fetcher_service(
            node, timeout_seconds=options.world_discovery_timeout
        )
        world_visualization = RvizVisualization(
            ros_node=node, frame_prefix=f"{PACKAGE_NAME}/"
        )
        if shared_world is None:
            world = World()
            cleanup.callback(world_visualization.stop)
        else:
            world = join_shared_world(node, timeout_seconds=options.world_fetch_timeout)
            synchronizer = WorldSynchronizer.from_world(world=world)
            cleanup.callback(synchronizer.close)

        descriptor = ModuleLoader().load_statechart_engine(
            ros_package_name=options.ros_pkg, module_name=options.ae
        )
        visualization = PerceptionVisualizationContext(
            publishes_snapshots=not options.headless
        )
        runner = StatechartRunner(
            world=world,
            engine=descriptor.build(world=world),
            visualization=visualization,
            tick_rate=options.tickrate,
            continuous=options.continuous and not options.once,
        )
        cleanup.callback(runner.close)
        runner.start()
        if options.graph:
            runner.statechart.visualize()
        viewers = None
        if not options.headless:
            viewers = StatechartViewers(
                visualization=visualization,
                ros_images=RosImageOutputs(node=node),
                enable_open3d=not options.no3d,
            )
            cleanup.callback(viewers.close)
            viewers.pump()
        logger.info("Running native RoboKudo engine %s", options.ae)
        while (
            rclpy.ok(context=node.context)
            and not requested_stop.is_set()
            and (viewers is None or not viewers.stop_requested)
        ):
            runner.tick()
            if (
                shared_world is None
                and world.root is not None
                and not world_visualization.is_rendering
            ):
                world_visualization.start(world=world)
            if viewers is not None:
                viewers.pump()
                if viewers.stop_requested:
                    break
            outcome = runner.engine.pipeline.life_cycle_state
            if runner.statechart.is_ended() or (options.once and outcome.is_terminal):
                return int(outcome != LifeCycleValue.SUCCEEDED)
            runner.executor.pacer.sleep()
    return 0


if __name__ == "__main__":
    sys.exit(main())
