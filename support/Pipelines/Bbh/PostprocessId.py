# Distributed under the MIT License.
# See LICENSE.txt for details.

import glob
import logging
from pathlib import Path
from typing import List, Optional, Union

import click
import yaml

from spectre.IO.H5 import open_volfiles, select_observation
from spectre.Pipelines.Bbh.ControlId import (
    DEFAULT_CONTROL_DELAY,
    DEFAULT_MAX_ITERATIONS,
    DEFAULT_RESIDUAL_TOLERANCE,
    TargetParams,
    control_id,
)
from spectre.Pipelines.Bbh.FindHorizon import (
    find_horizon,
    use_excision_as_horizon,
    vec_to_string,
)
from spectre.Strahlkorper import Frame, Strahlkorper
from spectre.support.Schedule import schedule, scheduler_options
from spectre.Visualization.ReadInputFile import find_event

logger = logging.getLogger(__name__)


def postprocess_id(
    id_input_file_path: Union[str, Path],
    id_run_dir: Optional[Union[str, Path]] = None,
    horizon_l_max: int = 16,
    horizons_file: Optional[Union[str, Path]] = None,
    control: bool = True,
    control_residual_tolerance: float = DEFAULT_RESIDUAL_TOLERANCE,
    control_max_iterations: int = DEFAULT_MAX_ITERATIONS,
    control_refinement_level: int = 1,
    control_polynomial_order: int = 6,
    control_delay: int = DEFAULT_CONTROL_DELAY,
    control_params: List[TargetParams] = [],
    evolve: bool = False,
    inspiral_lev: Optional[int] = None,
    eccentricity_control: bool = False,
    negative_expansion_bc: bool = True,
    pipeline_dir: Optional[Union[str, Path]] = None,
    **scheduler_kwargs,
):
    """Postprocess initial data after generation.

    This function is called automatically after the initial data has been
    generated (see the 'Next' section in the 'InitialData.yaml' input file), or
    manually by pointing the ID_INPUT_FILE_PATH to the input file of the initial
    data run. Also specify 'id_run_dir' if the initial data was run in a
    different directory than where the input file is.

    This function does the following:

    - Find apparent horizons in the data to determine quantities like the masses
      and spins of the black holes. These quantities are stored in the given
      'horizons_file' in subfiles 'Ah{A,B}.dat'. In addition, the horizon
      surface coordinates and coefficients are written to the 'horizons_file' in
      subfiles 'Ah{A,B}/Coordinates' and 'Ah{A,B}/Coefficients'.

    - If 'control' is set to True, run a control loop such that masses and
      spins of the horizons match the input parameters. See ControlId.py for
      details.

    - Start the inspiral if 'evolve' is set to True.

    Arguments:
      id_input_file_path: Path to the input file of the initial data run.
      id_run_dir: Directory of the initial data run. Paths in the input file are
        relative to this directory. If not provided, the directory of the input
        file is used.
      horizon_l_max: Maximum l-mode for the horizon search.
      horizons_file: Path to the file where the horizon data is written to.
        Default is 'Horizons.h5' in the 'id_run_dir'.
      control: Control BBH physical parameters (default: True).
      control_residual_tolerance: Residual tolerance used for control.
      control_max_iterations: Maximum of iterations allowed for control.
      control_refinement_level: h-refinement used for control.
      control_polynomial_order: p-refinement used for control.
      control_delay: Numer of iterations before control of delayed parameters
        starts. See ControlId.py for details.
      control_params: List of parameters to control. See ControlId.py
        for details.
      evolve: Evolve the initial data after postprocessing (default: False).
      inspiral_lev: Resolution for the inspiral after postprocessing. If set to
        None (the default value), then the value from the target parameters in
        'id_input_file_path' is used.
      negative_expansion_bc: Place the excisions inside of apparent horizons.
      pipeline_dir: Directory of the simulation, in which the pipeline
        creates its runs.
        Required if 'evolve' is set to True.
    """
    # Read input file
    with open(id_input_file_path, "r") as open_input_file:
        id_metadata, id_input_file = yaml.safe_load_all(open_input_file)
    target_params = id_metadata["TargetParams"]
    x_B, x_A = id_input_file["Background"]["Binary"]["XCoords"]
    y_offset, z_offset = id_input_file["Background"]["Binary"][
        "CenterOfMassOffset"
    ]
    id_domain = id_input_file["DomainCreator"]["BinaryCompactObject"]
    excision_radius_A = id_domain[f"ObjectA"]["InnerRadius"]
    excision_radius_B = id_domain[f"ObjectB"]["InnerRadius"]
    volfile_name = id_input_file["Observers"]["VolumeFileName"]
    id_subfile_name = find_event(
        "ObserveFields", "EventsAndTriggersAtIterations", id_input_file
    )["SubfileName"]

    # Find latest observation in output data
    if id_run_dir is None:
        id_run_dir = Path(id_input_file_path).resolve().parent
    id_volfiles = glob.glob(str(Path(id_run_dir) / (volfile_name + "*.h5")))
    obs_id, _ = select_observation(
        open_volfiles(id_volfiles, id_subfile_name), step=-1
    )

    # Find horizons and write to the output file
    if not horizons_file:
        horizons_file = Path(id_run_dir) / "Horizons.h5"
    for object_label, xcoord, excision_radius in zip(
        ["AhA", "AhB"], [x_A, x_B], [excision_radius_A, excision_radius_B]
    ):
        if negative_expansion_bc:
            _, horizon_quantities = find_horizon(
                id_volfiles,
                subfile_name=id_subfile_name,
                obs_id=obs_id,
                obs_time=0.0,
                initial_guess=Strahlkorper[Frame.Inertial](
                    l_max=horizon_l_max,
                    radius=excision_radius * 1.5,
                    center=[xcoord, y_offset, z_offset],
                ),
                output_surfaces_file=horizons_file,
                output_coeffs_subfile=f"{object_label}/Coefficients",
                output_coords_subfile=f"{object_label}/Coordinates",
                output_reductions_file=horizons_file,
                output_quantities_subfile=object_label,
            )
        else:
            _, horizon_quantities = use_excision_as_horizon(
                id_volfiles,
                subfile_name=id_subfile_name,
                obs_id=obs_id,
                obs_time=0.0,
                l_max=horizon_l_max,
                radius=excision_radius,
                center=[xcoord, y_offset, z_offset],
                output_reductions_file=horizons_file,
                output_quantities_subfile=object_label,
            )
        logger.info(
            f"{object_label} has mass"
            f" {horizon_quantities['ChristodoulouMass']:g} and spin"
            f" {vec_to_string(horizon_quantities['DimensionlessSpinVector'])}."
        )
    logger.info(f"Horizons found and written to {horizons_file}.")

    if control:
        last_control_run_dir = control_id(
            id_input_file_path=id_input_file_path,
            control_params=control_params,
            id_run_dir=id_run_dir,
            residual_tolerance=control_residual_tolerance,
            max_iterations=control_max_iterations,
            control_delay=control_delay,
            refinement_level=control_refinement_level,
            polynomial_order=control_polynomial_order,
            negative_expansion_bc=negative_expansion_bc,
        )
        id_run_dir = last_control_run_dir
        id_input_file_path = f"{last_control_run_dir}/InitialData.yaml"

    # Start the inspiral from the ID if requested
    if evolve:
        from spectre.Pipelines.Bbh.Inspiral import start_inspiral

        if inspiral_lev is None:
            inspiral_lev = target_params["EvolutionLev"]

        start_inspiral(
            id_input_file_path,
            id_run_dir=id_run_dir,
            id_subfile_name="VolumeData",
            continue_with_ringdown=not eccentricity_control,
            eccentricity_control=eccentricity_control,
            pipeline_dir=pipeline_dir,
            lev=inspiral_lev,
            **scheduler_kwargs,
        )


@click.command(name="postprocess-id", help=postprocess_id.__doc__)
@click.argument(
    "id_input_file_path",
    type=click.Path(
        exists=True,
        file_okay=True,
        dir_okay=False,
        readable=True,
        path_type=Path,
    ),
)
@click.option(
    "-i",
    "--id-run-dir",
    type=click.Path(
        exists=True,
        file_okay=False,
        dir_okay=True,
        readable=True,
        path_type=Path,
    ),
    help=(
        "Directory of the initial data run. Paths in the input file are"
        " relative to this directory."
    ),
    show_default="directory of the ID_INPUT_FILE_PATH",
)
@click.option(
    "--control",
    default=True,
    show_default=True,
    help="Control BBH physical parameters during postprocessing.",
)
@click.option(
    "--evolve",
    is_flag=True,
    help="Evolve the initial data after postprocessing.",
)
@click.option(
    "--inspiral-lev",
    "--lev",
    type=int,
    help=(
        "Resolution level for the inspiral. See 'start-inspiral' for details."
        " If None, the value from the target parameters in 'id_input_file_path'"
        " is used."
    ),
    default=None,
    show_default=True,
)
@click.option(
    "--pipeline-dir",
    "-d",
    type=click.Path(writable=True, path_type=Path),
    help="Directory of the simulation, in which the pipeline creates its runs.",
)
@click.option(
    "--horizon-l-max",
    type=click.IntRange(0, None),
    help="Maximum l-mode for the horizon search.",
    default=16,
    show_default=True,
)
@click.option(
    "--horizons-file",
    type=click.Path(writable=True, path_type=Path),
    help="Path to the file where the horizon data is written to.",
    show_default="Horizons.h5 in the ID_RUN_DIR",
)
@scheduler_options
def postprocess_id_command(**kwargs):
    _rich_traceback_guard = True  # Hide traceback until here
    postprocess_id(**kwargs)


if __name__ == "__main__":
    postprocess_id_command(help_option_names=["-h", "--help"])
