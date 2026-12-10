# Run the Offline Ecofill Example

The climate producer can write and validate an exchange on its own. To run the matching gap-filling example, load the qualified Linux/amd64 ecofill image supplied by the ecofill maintainers into local Docker. Start from the checkout root with the Python environment described in the [README](../../README.md).

```powershell
python examples/ecofill/run.py --example local_state/rf-example
```

Choose a fresh example directory. The runner generates synthetic hourly weather, target and reference observations, frozen recipes and a matching climate exchange. It runs ecofill validation, planning and gap filling offline and independently checks the outputs. The filled series is under `output/joint-smoke/filled.parquet` in the example directory.

For a station with a frozen recipe, put `recipes.json`, target `observations.parquet`, and its hourly NetCDF in a fresh input directory. Supply the actual station coordinates and a separate output directory:

```powershell
python examples/ecofill/prepare_station.py --inputs local_state/field-inputs --latitude 10.0 --longitude -70.0 --asset hourly.nc
python examples/ecofill/run.py --inputs local_state/field-inputs --output local_state/field-results
```

For multiple targets or custom lag support, supply the application request, local asset bindings and matching observations to `prepare_application.py --inputs DIRECTORY`. The example runner verifies the ecofill image identity before starting the consumer. [Exchange contract](../../contracts/climate_predictors_v2.md)

<!-- This document follows common-doc-guidelines.md.
See github.com/jlevy/practical-prose and review guidelines before editing.
-->
