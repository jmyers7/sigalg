"""Base class for stochastic processes."""

from __future__ import annotations

import inspect
from functools import cached_property, wraps
from typing import TYPE_CHECKING, Literal

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import MaxNLocator

from ...core.functions.random_vector import RandomVector
from ..transforms.process_transforms import ProcessTransformMethods

if TYPE_CHECKING:
    from collections.abc import Hashable

    from ...core.functions.random_variable import RandomVariable
    from ...core.indices.time import Time
    from ...core.measures.probability_measure import ProbabilityMeasure
    from ...core.sigma_algebras.filtration import Filtration
    from ...core.sigma_algebras.sigma_algebra import SigmaAlgebra
    from ...core.spaces.domain import Domain
    from ...typing.index_like import IndexLike
    from ...typing.mapping_like import MappingLike


class StochasticProcess(RandomVector, ProcessTransformMethods):
    r"""Base class for stochastic processes.

    See the Notes section below for the mathematical details.

    Parameters
    ----------
    domain : IndexLike | None, default=None
        The domain of the underlying probability space.
    sig_alg : SigmaAlgebra | None, default=None
        The sigma-algebra of the underlying probability space.
    measure : ProbabilityMeasure | None, default=None
        The probability measure of the underlying probability space.
    mapping : MappingLike | None, default=None
        The mapping defining the stochastic process.
    domain_name : Hashable | None, default=None
        The name of the domain.
    index : IndexLike | None, default=None
        The index for the stochastic process.
    index_name : Hashable | None, default=None
        The name of the index.
    name : Hashable | None, default=None
        The name of the stochastic process. If `None`, a default will be generated.

    Examples
    --------
    >>> from sigalg.core import ProbabilityMeasure, SampleSpace, SigmaAlgebra
    >>> from sigalg.processes import StochasticProcess

    Create a probability space and a stochastic process.

    >>> Omega = SampleSpace.from_sequence(size=3, variable_name="omega")
    >>> F = SigmaAlgebra(
    ...     domain=Omega,
    ...     mapping={
    ...         0: 0,
    ...         1: 0,
    ...         2: 1,
    ...     },
    ... )
    >>> P = ProbabilityMeasure.from_rand(domain=F, random_state=42)
    >>> X = StochasticProcess(
    ...     domain=Omega,
    ...     sig_alg=F,
    ...     measure=P,
    ...     mapping={
    ...         0: (0, 1),
    ...         1: (0, 1),
    ...         2: (1, 0),
    ...     },
    ... )
    >>> print(X)  # doctest: +NORMALIZE_WHITESPACE
    Stochastic process 'X':
    t      0  1
    omega
    0      0  1
    1      0  1
    2      1  0

    Notes
    -----
    Let $(\Omega, \mathcal{F}, P)$ be a probability space and let $T$ be a linearly-ordered set. A (*$T$-indexed*) *stochastic process* is a collection of random variables $X_t$ defined on the probability space, one for each $t\in T$.
    """

    _repr_name = "StochasticProcess"
    _str_name = "Stochastic process"
    _default_y_axis_label = "state"
    _default_name = "X"

    # --------------------- constructors --------------------- #

    def __init__(
        self,
        domain: IndexLike | None = None,
        sig_alg: SigmaAlgebra | None = None,
        measure: ProbabilityMeasure | None = None,
        mapping: MappingLike | None = None,
        domain_name: Hashable | None = None,
        index: IndexLike | None = None,
        index_name: Hashable | None = None,
        name: Hashable | None = None,
    ) -> None:
        super().__init__(
            domain=domain,
            sig_alg=sig_alg,
            measure=measure,
            mapping=mapping,
            domain_kind="SampleSpace",
            domain_name=domain_name,
            index=index,
            index_kind="Time",
            index_name=index_name,
            name=name,
        )

    @staticmethod
    def generator(func):
        """Decorator that handles common setup and execution for generation methods.

        The signature of `func` should be `func(cls, subclass_specific_kwargs, mode, n_trajectories, domain_name, index, length, name, random_state, **kwargs)`. See the `generate` method in `IIDProcess` for an example.
        """  # noqa: D401
        sig = inspect.signature(func)

        @wraps(func)
        def wrapper(
            *args, **kwargs
        ) -> StochasticProcess | tuple[StochasticProcess, ...]:
            bound = sig.bind(*args, **kwargs)
            bound.apply_defaults()

            cls = bound.arguments["cls"]
            process_params = bound.arguments.get("process_params")
            mode = bound.arguments.get("mode")
            n_trajectories = bound.arguments.get("n_trajectories")
            domain_name = bound.arguments.get("domain_name")
            index = bound.arguments.get("index")
            length = bound.arguments.get("length")
            name = bound.arguments.get("name")
            random_state = bound.arguments.get("random_state")

            index, random_state = cls._validate_and_return_generation_params(
                index=index,
                length=length,
                n_trajectories=n_trajectories,
                mode=mode,
                random_state=random_state,
            )

            if isinstance(process_params, dict):
                expected = {f"process_{i}" for i in range(1, len(process_params) + 1)}
                if process_params.keys() != expected:
                    raise ValueError(
                        "process_params must have keys process_1, ..., process_n."
                    )

                processes = []

                for n, parameters in enumerate(process_params.values(), 1):
                    subclass_kwargs = func(*args, **parameters, **kwargs)

                    name = parameters.get("name")
                    if name is None:
                        name = sig.parameters["name"].default + f"_{n}"

                    process = cls.__new__(cls)
                    process.domain_kind = "SampleSpace"
                    process.domain_name = (
                        domain_name if domain_name is not None else "Omega"
                    )
                    process.index_kind = "Time"
                    process.index_name = "T"
                    process.name = name

                    process._mode = mode
                    process._index = index
                    process._n_trajectories = n_trajectories
                    process._random_state = random_state

                    for key, value in subclass_kwargs.items():
                        setattr(process, "_" + key, value)

                    processes.append(process)

                if mode == "enum":
                    return cls._multiple_enumeration_logic(processes)
                else:
                    return cls._multiple_simulation_logic(processes)

            else:
                subclass_kwargs = func(*args, **kwargs)

                if name is None:
                    name = sig.parameters["name"].default

                process = cls.__new__(cls)
                process.domain_kind = "SampleSpace"
                process.domain_name = (
                    domain_name if domain_name is not None else "Omega"
                )
                process.index_kind = "Time"
                process.index_name = "T"
                process.name = name

                process._mode = mode
                process._index = index
                process._n_trajectories = n_trajectories
                process._random_state = random_state

                for key, value in subclass_kwargs.items():
                    setattr(process, "_" + key, value)

                if mode == "enum":
                    return process._enumeration_logic()
                else:
                    return process._simulation_logic()

        return classmethod(wrapper)

    @generator
    def generate(
        cls,
        *,
        mode: Literal["enum", "sim"] = "sim",
        n_trajectories: int | None = None,
        domain_name: Hashable | None = None,
        index: IndexLike | None = None,
        length: int | None = None,
        name: Hashable = "X",
        random_state: int | np.random.Generator | None = None,
    ) -> StochasticProcess | tuple[StochasticProcess, ...]:
        """Generate trajectories of the stochastic process by either exhaustive enumeration or Monte Carlo simulation.

        This is an abstract method that must be implemented in subclasses. It should validate any subclass-specific parameters, pack them into a dictionary, and return the dictionary. Provided that the subclass decorates its `generate` method with the `@generator` decorator, the base class will handle the rest of the generation logic. The implementation of the `generate` method in the subclass `IIDProcess` is a good template to review to help understand the needed steps.

        Parameters
        ----------
        mode : Literal["enum", "sim"], default="sim"
            Whether to generate trajectories by exhaustive enumeration or Monte Carlo simulation.
        n_trajectories : int | None, default=None
            The number of trajectories to simulate. This parameter is ignored if the generation mode is set to `enum`.
        domain_name : Hashable | None, default=None
            The name of the domain. If `None`, a default will be generated.
        index : IndexLike | None, default=None
            The index of the stochastic process. One of `index` or `length` must be provided; if both are provided, the length of `index` must match `length`.
        length : int | None, default=None
            The length of the trajectories of the stochastic process. One of `index` or `length` must be provided; if both are provided, the length of `index` must match `length`. Continuous-time subclasses omit this parameter.
        name : Hashable, default="X"
            The name of the stochastic process.
        random_state : int | np.random.Generator | None, default=None
            An optional random state for reproducibility.

        Returns
        -------
        process : StochasticProcess | tuple[StochasticProcess, ...]
            An instance of the subclass carrying the generated trajectories, or a tuple of such instances if the subclass supports generating several processes at once.
        """
        raise NotImplementedError(f"Generation is not implemented for {cls.__name__}.")

    def regenerate(self) -> None:
        """Regenerate the trajectories of the stochastic process using the current parameters.

        Examples
        --------
        >>> from sigalg.core import Time
        >>> from sigalg.processes import RandomWalk

        Generate a symmetric random walk (i.e., with `p=0.5`) and print its trajectories and probability measure.

        >>> T = Time.discrete(start=1, length=2)
        >>> X = RandomWalk.generate(mode="enum", p=0.5, initial_state=0, index=T)
        >>> print(X)  # doctest: +NORMALIZE_WHITESPACE
        Random walk 'X':
        t       1  2  3
        omega
        0      0  1  2
        1      0  1  0
        2      0 -1  0
        3      0 -1 -2
        >>> print(X.measure)  # doctest: +NORMALIZE_WHITESPACE
        Probability measure 'P':
                   P
        omega
        0       0.25
        1       0.25
        2       0.25
        3       0.25

        Set the `p` parameter to `0.7`, regenerate the trajectories, and print the new probability measure.

        >>> X.p = 0.7
        >>> X.regenerate()
        >>> print(X.measure)  # doctest: +NORMALIZE_WHITESPACE
        Probability measure 'P':
                   P
        omega
        0      0.49
        1      0.21
        2      0.21
        3      0.09
        """
        self_dict = {
            key: value
            for key, value in self.__dict__.items()
            if not key.startswith("_")
        }
        self_dict.update(
            {
                key[1:]: value
                for key, value in self.__dict__.items()
                if key.startswith("_")
            }
        )

        generate_params = list(inspect.signature(type(self).generate).parameters)
        params = {
            key: value for key, value in self_dict.items() if key in generate_params
        }

        try:
            new_process = type(self).generate(**params)

        except Exception as e:
            raise RuntimeError(
                "Failed to regenerate the stochastic process. Perhaps you have not initially called the 'generate' method."
            ) from e

        self.__dict__.update(new_process.__dict__)
        self.__dict__.pop("_fit_info", None)

    # TODO: add input validation
    @classmethod
    def from_time(
        cls,
        time: Time | None = None,
        n_trajectories: int | None = None,
        process: StochasticProcess | None = None,
        name: Hashable | None = None,
    ) -> StochasticProcess:
        """Pass."""
        from ...core.measures.probability_measure import ProbabilityMeasure
        from ...core.spaces.sample_space import SampleSpace

        if process is not None and time is None:
            time = process.time
            domain, sig_alg, measure = process.prob_space
        elif process is None and time is not None:
            if n_trajectories is None:
                raise TypeError("If time is given, so must n_trajectories.")
            domain = SampleSpace.from_sequence(size=n_trajectories)
            measure = ProbabilityMeasure.uniform(domain)
            sig_alg = measure.sig_alg

        data = pd.DataFrame(
            [time.data] * len(domain), index=domain.data, columns=time.data
        )

        if name is None:
            name = time.name + "_process"

        return cls._from_validated(
            data=data,
            sig_alg=sig_alg,
            measure=measure,
            index_kind="Time",
            index_name=time.name,
            name=name,
        )

    # --------------------- enumeration methods --------------------- #

    def _enumeration_logic(self) -> StochasticProcess:
        """Calls the subclass-specific overriden methods `_enumeration_subclass_hook` and `_generate_exact_prob_measure` to generate trajectories and the underlying probability space, and returns `self`.

        This method is not meant to be overriden by subclasses. Leave it as is.
        """  # noqa: D401
        from ...validation.mapping_validator import MappingValidator

        mapping = self._enumeration_subclass_hook()

        v = MappingValidator(
            mapping=mapping,
            domain_kind="SampleSpace",
            index=self._index,
            index_kind="Time",
            multi_dim_outputs=True,
            name=self.name,
        )
        self.data = v.data
        self.name = v.name
        self.measure = self._generate_exact_prob_measure(self.domain)
        self.sig_alg = self.measure.sig_alg
        self.kind = "any"

        return self

    def _enumeration_subclass_hook(self) -> pd.DataFrame:
        """Abstract hook for enumeration logic.

        This method must be implemented in subclasses to define how to enumerate trajectories. It will use any subclass-specific attributes of `self` to generate a `pd.DataFrame` whose rows are trajectories of the stochastic process.

        The implementation of `_enumeration_subclass_hook` in the subclass `IIDProcess` is a good template to review to help understand the needed steps.

        Returns
        -------
        trajectories : pd.DataFrame
            A data frame containing the trajectories of the stochastic process.
        """
        raise NotImplementedError("Not implemented.")

    @classmethod
    def _multiple_enumeration_logic(
        cls, processes: list[StochasticProcess]
    ) -> tuple[StochasticProcess, ...]:
        """Calls the subclass-specific overriden method `_multiple_enumeration_subclass_hook` to generate trajectories and the underlying probability space.

        This method is not meant to be overriden by subclasses. Leave it as is.
        """  # noqa: D401
        raise NotImplementedError("Not implemented yet.")

    @classmethod
    def _multiple_enumeration_subclass_hook(
        cls, processes: list[StochasticProcess]
    ) -> list[pd.DataFrame]:
        raise NotImplementedError("Not implemented.")

    def _generate_exact_prob_measure(self, domain: Domain) -> ProbabilityMeasure:
        """Generate the exact probability measure for an enumerated stochastic process.

        Subclasses that support enumeration should implement this method to generate the exact probability measure based on the enumerated trajectories.

        The implementation of `_generate_exact_prob_measure` in the subclass `IIDProcess` is a good template to review to help understand the needed steps.

        Parameters
        ----------
        domain : Domain
            The domain of the underlying probability space.

        Returns
        -------
        prob_measure : ProbabilityMeasure
            The exact probability measure for the enumerated stochastic process.
        """
        raise NotImplementedError(
            "Method to generate exact probability measure not implemented."
        )

    # --------------------- simulation methods --------------------- #

    def _simulation_logic(self) -> StochasticProcess:
        """Calls the subclass-specific overriden method `_simulation_subclass_hook` to generate trajectories and the underlying probability space, and returns `self`.

        This method is not meant to be overriden by subclasses. Leave it as is.
        """  # noqa: D401
        return self._attach_trajectories(self._simulation_subclass_hook())

    def _simulation_subclass_hook() -> pd.DataFrame:
        """Abstract hook for simulation logic.

        This method must be implemented in subclasses to define how to simulate trajectories. It will use any subclass-specific attributes of `self` to generate a `pd.DataFrame` whose rows are trajectories of the stochastic process.

        The implementation of `_simulation_subclass_hook` in the subclass `IIDProcess` is a good template to review to help understand the needed steps.

        Returns
        -------
        trajectories : pd.DataFrame
            A data frame containing the trajectories of the stochastic process.
        """
        raise NotImplementedError("Not implemented.")

    def _attach_trajectories(self, mapping: pd.DataFrame) -> StochasticProcess:
        """Attach a data frame of trajectories to `self`, equipping the sample space with the uniform (empirical) probability measure, and return `self`.

        This method is not meant to be overriden by subclasses. Leave it as is.
        """  # noqa: D401
        from ...core.measures.probability_measure import ProbabilityMeasure
        from ...validation.mapping_validator import MappingValidator

        v = MappingValidator(
            mapping=mapping,
            domain_kind="SampleSpace",
            index=self._index,
            index_kind="Time",
            multi_dim_outputs=True,
            name=self.name,
        )

        self.data = v.data
        self.name = v.name
        self.measure = ProbabilityMeasure.uniform(self.domain)
        self.sig_alg = self.measure.sig_alg
        self.kind = "any"

        return self

    @classmethod
    def _multiple_simulation_logic(
        cls, processes: list[StochasticProcess]
    ) -> tuple[StochasticProcess, ...]:
        """Calls the subclass-specific overriden method `_multiple_simulation_subclass_hook` to generate trajectories and the underlying probability space.

        This method is not meant to be overriden by subclasses. Leave it as is.
        """  # noqa: D401
        from ...core.measures.probability_measure import ProbabilityMeasure
        from ...validation.mapping_validator import MappingValidator

        mappings = cls._multiple_simulation_subclass_hook(processes)

        for mapping, process in zip(mappings, processes):
            v = MappingValidator(
                mapping=mapping,
                domain_kind="SampleSpace",
                index=process._index,
                index_kind="Time",
                multi_dim_outputs=True,
                name=process.name,
            )

            process.data = v.data
            process.name = v.name
            process.measure = ProbabilityMeasure.uniform(process.domain)
            process.sig_alg = process.measure.sig_alg
            process.kind = "any"

        return tuple(processes)

    @classmethod
    def _multiple_simulation_subclass_hook(
        cls, processes: list[StochasticProcess]
    ) -> list[pd.DataFrame]:
        """Abstract hook for simulation logic of multiple processes."""
        raise NotImplementedError("Not implemented.")

    # --------------------- validation methods --------------------- #

    @staticmethod
    def _validate_and_return_generation_params(
        mode: Literal["enum", "sim"] | None = None,
        index: Time | IndexLike | None = None,
        length: int | None = None,
        n_trajectories: int | None = None,
        n_processes: int | None = None,
        random_state: int | np.random.Generator | None = None,
    ) -> tuple[Time, np.random.Generator]:
        from ...core.indices.time import Time

        if mode is not None:
            if not isinstance(mode, str):
                raise TypeError("mode must be a string.")
            if mode not in ["enum", "sim"]:
                raise ValueError("mode must be either 'enum' or 'sim'.")

        if length is not None:
            if not isinstance(length, int):
                raise TypeError("If given, length must be an integer.")
            if length <= 0:
                raise ValueError("If given, length must be positive.")
        if not isinstance(index, Time):
            index = Time(index) if index is not None else None
        if index is not None and not isinstance(index, Time):
            raise TypeError("If given, index must be an instance of Time.")
        if length is None and index is None:
            raise ValueError("One or the other of length or index must be given.")
        if (length is not None and index is not None) and (length != len(index)):
            raise ValueError(
                "If both length and index are given, the lengths must be consistent."
            )
        if n_trajectories is not None:
            if not isinstance(n_trajectories, int):
                raise TypeError("If given, n_trajectories must be an integer.")
            if n_trajectories <= 0:
                raise ValueError("If given, n_trajectories must be positive.")
        if n_trajectories is None and mode == "sim":
            raise TypeError(
                "If the generation mode is 'sim', n_trajectories must not be None."
            )
        if n_processes is not None and (
            not isinstance(n_processes, int) or n_processes <= 0
        ):
            raise ValueError("n_processes must be a positive integer.")

        if random_state is not None and not isinstance(
            random_state, (int, np.random.Generator)
        ):
            raise TypeError(
                "random_state must be an integer, np.random.Generator, or None."
            )

        return (
            Time.discrete(length=length) if index is None else index,
            (
                random_state
                if isinstance(random_state, np.random.Generator)
                else np.random.default_rng(random_state)
            ),
        )

    # --------------------- properties --------------------- #

    @property
    def mode(self) -> Literal["enum", "sim"] | None:
        """Get the generation mode of the process.

        The `mode` property is settable. If the trajectories of a process were first generated by calling `from_enumeration`, be sure to set the `n_trajectories` and `random_state` properties before setting the `mode` property to `sim`. See the Examples section below for usage.

        Returns
        -------
        mode : Literal["enum", "sim"] | None:
            The generation mode of the process, or `None` if it has not yet been set.

        Examples
        --------
        >>> from scipy.stats import bernoulli
        >>> from sigalg.core import Time
        >>> from sigalg.processes import IIDProcess, RandomWalk

        Exhaustively enumerate all trajectories of an IID Bernoulli process.

        >>> T = Time.discrete(length=2)
        >>> X = IIDProcess.generate(
        ...     mode="enum",
        ...     distribution=bernoulli(0.75),
        ...     support=[0, 1],
        ...     index=T,
        ... )
        >>> print(X)  # doctest: +NORMALIZE_WHITESPACE
        IID process 'X':
        t       0  1  2
        omega
        0       0  0  0
        1       0  0  1
        2       0  1  0
        3       0  1  1
        4       1  0  0
        5       1  0  1
        6       1  1  0
        7       1  1  1

        Set the `n_trajectories` and `random_state` properties before setting `mode` to `sim`. Regenerate the trajectories and print them.

        >>> X.n_trajectories = 10
        >>> X.random_state = 42
        >>> X.mode = "sim"
        >>> X.regenerate()
        >>> print(X)  # doctest: +NORMALIZE_WHITESPACE
        IID process 'X':
        t      0  1  2
        omega
        0      0  1  0
        1      1  1  0
        2      0  0  1
        3      1  1  0
        4      1  0  1
        5      1  1  1
        6      0  1  0
        7      1  0  0
        8      0  1  1
        9      1  1  1

        Now, we go the other way. First simulate trajectories of a random walk, and then switch the generation mode to `enumeration`.

        >>> Y = RandomWalk.generate(
        ...     mode="sim",
        ...     p=0.7,
        ...     initial_state=0,
        ...     n_trajectories=10,
        ...     index=T,
        ...     random_state=42,
        ...     name="Y",
        ... )
        >>> print(Y)  # doctest: +NORMALIZE_WHITESPACE
        Random walk 'Y':
        t       0  1  2
        omega
        0       0 -1  0
        1       0 -1  0
        2       0  1  0
        3       0 -1 -2
        4       0  1  2
        5       0  1  0
        6       0  1  0
        7       0  1  2
        8       0  1  2
        9       0 -1  0
        >>> Y.mode = "enum"
        >>> Y.regenerate()
        >>> print(Y)  # doctest: +NORMALIZE_WHITESPACE
        Random walk 'Y':
        t       0  1  2
        omega
        0      0  1  2
        1      0  1  0
        2      0 -1  0
        3      0 -1 -2
        """
        return self._mode

    @mode.setter
    def mode(self, value: Literal["enum", "sim"]) -> None:
        """Set the generation mode of the process.

        If the trajectories of a process were first generated by calling `from_enumeration`, be sure to set the `n_trajectories` and `random_state` properties before setting the `mode` property to `sim`. See the Examples section below for usage.

        Parameters
        ----------
        value : Literal["enum", "sim"]
            The new value for `mode`.
        """
        if value not in ["enum", "sim"]:
            raise ValueError("mode must be either 'enum' or 'sim'.")

        if self.mode == value:
            return

        if self.mode == "enum" and value == "sim":
            if self.n_trajectories is None:
                raise ValueError(
                    "To switch from enumeration to simulation, the n_trajectories property must be set."
                )
            if self.random_state is None:
                raise ValueError(
                    "To switch from enumeration to simulation, the random_state property must be set."
                )

        self._mode = value

    @property
    def is_discrete_time(self) -> bool | None:
        """Whether the stochastic process is a discrete-time process.

        Returns
        -------
        is_discrete_time : bool | None
            `True` if the stochastic process is discrete-time, `False` if it is continuous-time, and `None` if the time index is not set.
        """
        return self.time.is_discrete if self.time is not None else None

    @property
    def time(self) -> Time | None:
        """Get the time index of the process.

        This property is an alias for the `index` property of the superclass `RandomVector`.

        The `time` property is settable. See the Examples section below for usage.

        Returns
        -------
        time : Time | None
            The time index of the stochastic process.

        Examples
        --------
        >>> from scipy.stats import bernoulli
        >>> from sigalg.core import Time
        >>> from sigalg.processes import IIDProcess

        Generate trajectories of an IID process with an explicit time index.

        >>> T = Time.discrete(length=2)
        >>> X = IIDProcess.generate(
        ...     mode="sim",
        ...     distribution=bernoulli(0.75),
        ...     support=[0, 1],
        ...     n_trajectories=10,
        ...     index=T,
        ...     random_state=42,
        ... )
        >>> print(X)  # doctest: +NORMALIZE_WHITESPACE
        IID process 'X':
        t       0  1  2
        omega
        0       0  1  0
        1       1  1  0
        2       0  0  1
        3       1  1  0
        4       1  0  1
        5       1  1  1
        6       0  1  0
        7       1  0  0
        8       0  1  1
        9       1  1  1

        Set the time index and regenerate the trajectories.

        >>> X.time = Time.discrete(length=3)
        >>> X.regenerate()
        >>> print(X)  # doctest: +NORMALIZE_WHITESPACE
        IID process 'X':
        t       0  1  2  3
        omega
        0       1  0  1  1
        1       1  1  1  1
        2       1  1  1  0
        3       1  1  0  0
        4       1  1  1  1
        5       1  1  0  1
        6       1  0  1  1
        7       1  1  1  1
        8       1  0  1  1
        9       1  1  1  1
        """
        return self.index

    @time.setter
    def time(self, value: Time | IndexLike) -> None:
        """Set the time index of the process.

        Parameters
        ----------
        value : Time | IndexLike
            The new time index of the process.
        """
        from ...core.indices.time import Time

        if self.time == value:
            return
        if not isinstance(value, Time):
            value = Time(value)
        self._index = value

    @property
    def length(self) -> int | None:
        """Get the length of the trajectories of the process, defined as the length of the underlying time interval.

        The `length` property is settable. See the Examples section below for usage.

        Returns
        -------
        length : int | None
            The length of the trajectories of the process, or `None` if the trajectories have not been generated.

        Examples
        --------
        >>> from scipy.stats import bernoulli
        >>> from sigalg.processes import IIDProcess

        Generate trajectories of an IID process with a specified length.

        >>> X = IIDProcess.generate(
        ...     mode="sim",
        ...     distribution=bernoulli(0.75),
        ...     support=[0, 1],
        ...     n_trajectories=10,
        ...     length=2,
        ...     random_state=42,
        ... )
        >>> print(X)  # doctest: +NORMALIZE_WHITESPACE
        IID process 'X':
        t       0  1  2
        omega
        0       0  1  0
        1       1  1  0
        2       0  0  1
        3       1  1  0
        4       1  0  1
        5       1  1  1
        6       0  1  0
        7       1  0  0
        8       0  1  1
        9       1  1  1

        Set the length of the trajectories and regenerate the process.

        >>> X.length = 3
        >>> X.regenerate()
        >>> print(X)  # doctest: +NORMALIZE_WHITESPACE
        IID process 'X':
        t       0  1  2  3
        omega
        0       1  0  1  1
        1       1  1  1  1
        2       1  1  1  0
        3       1  1  0  0
        4       1  1  1  1
        5       1  1  0  1
        6       1  0  1  1
        7       1  1  1  1
        8       1  0  1  1
        9       1  1  1  1
        """
        return len(self.time) - 1 if self.time is not None else None

    @length.setter
    def length(self, value: int) -> None:
        """Set the length of the trajectories of the process.

        Parameters
        ----------
        value : int
            The new length of the trajectories.
        """
        from ...core.indices.time import Time

        if not self.time.is_discrete:
            raise AttributeError(
                f"The length of a {type(self)._str_name} cannot be set, since it is a "
                "continuous-time process. Set the `time` property instead."
            )
        if self.length == value:
            return
        self._index = Time.discrete(length=value)
        self._length = None

    @property
    def n_trajectories(self) -> int | None:
        """Get the number of trajectories in the stochastic process.

        The `n_trajectories` property is settable. See the Examples section below for usage.

        Returns
        -------
        n_trajectories : int | None
            The number of trajectories in the stochastic process, or `None` if trajectories have not been simulated.

        Examples
        --------
        >>> from scipy.stats import bernoulli
        >>> from sigalg.core import Time
        >>> from sigalg.processes import IIDProcess

        Simulate ten trajectories of an IID process.

        >>> T = Time.discrete(length=2)
        >>> X = IIDProcess.generate(
        ...     mode="sim",
        ...     distribution=bernoulli(0.75),
        ...     support=[0, 1],
        ...     n_trajectories=10,
        ...     index=T,
        ...     random_state=42,
        ... )
        >>> print(X)  # doctest: +NORMALIZE_WHITESPACE
        IID process 'X':
        t       0  1  2
        omega
        0       0  1  0
        1       1  1  0
        2       0  0  1
        3       1  1  0
        4       1  0  1
        5       1  1  1
        6       0  1  0
        7       1  0  0
        8       0  1  1
        9       1  1  1

        Set the number of trajectories to 5 and regenerate the process.

        >>> X.n_trajectories = 5
        >>> X.regenerate()
        >>> print(X)  # doctest: +NORMALIZE_WHITESPACE
        IID process 'X':
        t       0  1  2
        omega
        0       1  0  1
        1       1  1  1
        2       1  1  1
        3       1  1  0
        4       1  1  0
        """
        if hasattr(self, "_n_trajectories") and self._n_trajectories is not None:
            return self._n_trajectories
        elif self.data is not None:
            return self.data.shape[0]
        else:
            return None

    @n_trajectories.setter
    def n_trajectories(self, value: int) -> None:
        """Set the number of trajectories of the stochastic process.

        Parameters
        ----------
        value : int
            The new value for `n_trajectories`.
        """
        if not isinstance(value, int):
            raise TypeError("n_trajectories must be an integer.")
        if value <= 0:
            raise ValueError("n_trajectories must be positive.")

        if self.n_trajectories == value:
            return
        self._n_trajectories = value

    @property
    def random_state(self) -> int | np.random.Generator | None:
        """Get the random state of the stochastic process.

        The `random_state` property is settable. See the Examples section below for usage.

        Returns
        -------
        random_state : int | np.random.Generator | None
            The random state of the stochstic process.

        Examples
        --------
        >>> from scipy.stats import bernoulli
        >>> from sigalg.core import Time
        >>> from sigalg.processes import IIDProcess

        Simulate ten trajectories of an IID process with a specified random state.

        >>> T = Time.discrete(length=2)
        >>> X = IIDProcess.generate(
        ...     mode="sim",
        ...     distribution=bernoulli(0.75),
        ...     support=[0, 1],
        ...     n_trajectories=10,
        ...     index=T,
        ...     random_state=42,
        ... )
        >>> print(X)  # doctest: +NORMALIZE_WHITESPACE
        IID process 'X':
        t       0  1  2
        omega
        0       0  1  0
        1       1  1  0
        2       0  0  1
        3       1  1  0
        4       1  0  1
        5       1  1  1
        6       0  1  0
        7       1  0  0
        8       0  1  1
        9       1  1  1

        Set the random state to a different value and regenerate the process.

        >>> X.random_state = 101
        >>> X.regenerate()
        >>> print(X)  # doctest: +NORMALIZE_WHITESPACE
        IID process 'X':
        t       0  1  2
        omega
        0       0  1  0
        1       1  1  0
        2       0  1  0
        3       1  0  1
        4       1  1  0
        5       1  1  1
        6       1  1  1
        7       1  1  1
        8       0  0  1
        9       1  0  0
        """
        return self._random_state

    @random_state.setter
    def random_state(self, value: int | np.random.Generator) -> None:
        """Set the random state of the stochastic process.

        See the docstring of the getter method for more details.

        Parameters
        ----------
        value : int | np.random.Generator
            The new value for `random_state`.
        """
        if not isinstance(value, (int, np.random.Generator)):
            raise TypeError("random_state must be an integer or np.random.Generator.")

        if self.random_state == value:
            return
        self._random_state = value

    @cached_property
    def natural_filtration(self) -> Filtration | None:
        r"""Get the natural filtration of the stochastic process.

        See the Notes section below for the mathematical details.

        Returns
        -------
        natural_filtration : Filtration | None
            The natural filtration of the stochastic process.

        Examples
        --------
        >>> from scipy.stats import bernoulli
        >>> from sigalg.processes import IIDProcess

        Exhaustively enumerate all length-2 trajectories of an IID Bernoulli process.

        >>> X = IIDProcess.generate(
        ...     mode="enum",
        ...     distribution=bernoulli(p=0.5),
        ...     support=[0, 1],
        ...     length=2,
        ... )
        >>> print(X)  # doctest: +NORMALIZE_WHITESPACE
        IID process 'X':
        t       0  1  2
        omega
        0       0  0  0
        1       0  0  1
        2       0  1  0
        3       0  1  1
        4       1  0  0
        5       1  0  1
        6       1  1  0
        7       1  1  1

        Print its natural filtration. Notice that the atom identifiers of the sigma-algebras are partial trajectories of the process.

        >>> print(X.natural_filtration)  # doctest: +NORMALIZE_WHITESPACE
        Filtration 'F'
        ==============
        <BLANKLINE>
        * Time 'T':
         t
         0
         1
         2
        <BLANKLINE>
        * At index 0:
        Sigma algebra 'F_0':
               F_0
        omega
        0        0
        1        0
        2        0
        3        0
        4        1
        5        1
        6        1
        7        1
        <BLANKLINE>
        * At index 1:
        Sigma algebra 'F_1':
        i      0  1
        omega
        0      0  0
        1      0  0
        2      0  1
        3      0  1
        4      1  0
        5      1  0
        6      1  1
        7      1  1
        <BLANKLINE>
        * At index 2:
        Sigma algebra 'F_2':
        i      0  1  2
        omega
        0      0  0  0
        1      0  0  1
        2      0  1  0
        3      0  1  1
        4      1  0  0
        5      1  0  1
        6      1  1  0
        7      1  1  1

        Notes
        -----
        Given a stochastic process $X_t$ indexed by $T$, the natural filtration is defined as the collection of $\sigma$-algebras $\mathcal{F}_t$ where $\mathcal{F}_t = \sigma(X_s : s \leq t)$ for each $t \in T$.
        """
        from ...core.sigma_algebras.filtration import Filtration

        if self.data is not None:
            data = pd.DataFrame(
                {
                    t: (
                        self.data.loc[:, :t].apply(tuple, axis=1)
                        if t != self.time.data[0]
                        else self.data.loc[:, self.time.data[0]].squeeze()
                    )
                    for t in self.time
                },
                columns=self.time.data,
            )

            variable_names = {
                t: list(self.component_names.values())[: s + 1]
                for t, s in zip(self.time, range(len(self.component_names)))
            }

            natural_filtration = Filtration(
                sig_algs=data, index=self.time, variable_names=variable_names
            )
            # HACK: there should be an explicit domain parameter for Filtration
            natural_filtration._domain = self.domain

            return natural_filtration

        else:
            return None

    @cached_property
    def last_rv(self) -> RandomVariable:
        """Get the random variable corresponding to the last time point.

        Returns
        -------
        last_rv : RandomVariable
            The random variable corresponding to the last time point.

        Examples
        --------
        >>> from scipy.stats import bernoulli
        >>> from sigalg.processes import IIDProcess

        Exhaustively enumerate all length-2 trajectories of an IID Bernoulli process.

        >>> X = IIDProcess.generate(
        ...     mode="enum",
        ...     distribution=bernoulli(p=0.5),
        ...     support=[0, 1],
        ...     length=2,
        ... )
        >>> print(X)  # doctest: +NORMALIZE_WHITESPACE
        IID process 'X':
        t       0  1  2
        omega
        0       0  0  0
        1       0  0  1
        2       0  1  0
        3       0  1  1
        4       1  0  0
        5       1  0  1
        6       1  1  0
        7       1  1  1

        Get the last random variable of the process.

        >>> print(X.last_rv)  # doctest: +NORMALIZE_WHITESPACE
        Random variable 'X_2':
              X_2
        omega
        0       0
        1       1
        2       0
        3       1
        4       0
        5       1
        6       0
        7       1
        """
        if self.data is not None:
            name = f"{self.name}_{self.time[-1]}".replace(".", "_")
            return self.components[-1].with_name(name)

        else:
            return None

    # --------------------- methods --------------------- #

    def __len__(self) -> int:
        """Get the length of the stochastic process, defined as the length of the underlying time interval.

        Returns
        -------
        length : int
            The length of the stochastic process.
        """
        return len(self.time) - 1 if self.time is not None else None

    # --------------------- martingale methods --------------------- #

    def is_martingale(
        self,
        filtration: Filtration | None = None,
        prob_measure: ProbabilityMeasure | None = None,
        kind: Literal["plain", "sub", "super"] = "plain",
        rtol: float = 1e-05,
        atol: float = 1e-08,
    ) -> bool:
        r"""Check if the stochastic process is a martingale with respect to an optional filtration.

        Beware that the check is computationally intensive, as it requires calculating conditional expectations at each time step.

        See the Notes section below for the mathematical details.

        Parameters
        ----------
        filtration : Filtration | None, default=None
            The filtration with respect to which the martingale property is checked. If None, the natural filtration of the process is used.
        prob_measure : ProbabilityMeasure | None, default=None
            The probability measure with respect to which the martingale property is checked. If `None`, the probability measure of the process is used.
        rtol : float, default=1e-05
            The relative tolerance parameter for numerical comparison. Internally passed to `numpy.allclose`.
        atol : float, default=1e-08
            The absolute tolerance parameter for numerical comparison. Internally passed to `numpy.allclose`.

        Returns
        -------
        is_martingale : bool
            `True` if the stochastic process is a martingale, `False` otherwise.

        Examples
        --------
        >>> from sigalg.core import Time
        >>> from sigalg.processes import RandomWalk

        A symmetric random walk (i.e., with `p=0.5`) is a martingale.

        >>> T = Time.discrete(start=1, length=2)
        >>> X = RandomWalk.generate(mode="enum", p=0.5, initial_state=0, index=T)
        >>> print(X)  # doctest: +NORMALIZE_WHITESPACE
        Random walk 'X':
        t       1  2  3
        omega
        0      0  1  2
        1      0  1  0
        2      0 -1  0
        3      0 -1 -2
        >>> print(X.is_martingale())
        True

        A random walk with `p > 0.5` is a submartingale.

        >>> X.p = 0.7
        >>> X.regenerate()
        >>> print(X.is_martingale(kind="sub"))
        True

        A random walk with `p < 0.5` is a supermartingale.

        >>> X.p = 0.2
        >>> X.regenerate()
        >>> print(X.is_martingale(kind="super"))
        True

        Notes
        -----
        Let $X_t$ be a stochastic process with index set $T$ on a probability space $(\Omega, \mathcal{F}, P)$ and let $\mathcal{F}_t$ be a filtration of $\mathcal{F}$. The process $X_t$ is said to be a *martingale* with respect to the filtration $\mathcal{F}_t$ if it satisfies the following conditions: (1) It is adapted to the filtration, meaning that $X_t$ is $\mathcal{F}_t$-measurable for all $t \in T$, and (2) it satisfies the martingale property

        $$
        E(X_{t+1} | \mathcal{F}_t) = X_t
        $$

        for all $t\in T$ for which $t+1 \in T$.
        """
        from ...core.measures.probability_measure import ProbabilityMeasure
        from ...core.sigma_algebras.filtration import Filtration

        if self.data is None:
            raise ValueError(
                "Data must be generated before checking martingale property."
            )
        if filtration is not None:
            if not isinstance(filtration, Filtration):
                raise TypeError(
                    "If filtration is provided, it must be an instance of Filtration."
                )
            if filtration.domain != self.sample_space:
                raise TypeError(
                    "If filtration is provided, its sample space must match the sample_space of the process."
                )
            if filtration.index != self.time:
                raise TypeError(
                    "If filtration is provided, its index must match the index of the process."
                )
        if prob_measure is not None:
            if not isinstance(prob_measure, ProbabilityMeasure):
                raise TypeError(
                    "If prob_measure is provided, it must be an instance of ProbabilityMeasure."
                )
            if prob_measure.domain != self.sample_space:
                raise TypeError(
                    "If prob_measure is provided, its sample space must match the sample_space of the process."
                )

        if filtration is None:
            filtration = self.natural_filtration

        if prob_measure is None:
            prob_measure = self.prob_measure

        for t_prev, t_curr in zip(self.time[:-1], self.time[1:]):
            df = pd.DataFrame(
                {
                    "atom ID": filtration.data[t_prev],
                    "rv": self[t_curr].data,
                    "probability": prob_measure.data,
                }
            )
            weighted_sum = (
                (df["probability"] * df["rv"]).groupby(df["atom ID"]).transform("sum")
            )
            group_probs = df["probability"].groupby(df["atom ID"]).transform("sum")
            expectation = weighted_sum / group_probs

            x_prev = self[t_prev].data
            tol = atol + rtol * np.abs(x_prev)
            is_close = np.allclose(expectation, x_prev, rtol=rtol, atol=atol)
            is_geq = np.all(expectation >= x_prev - tol)
            is_leq = np.all(expectation <= x_prev + tol)

            if kind == "plain" and not is_close:
                return False
            elif kind == "sub" and not is_geq:
                return False
            elif kind == "super" and not is_leq:
                return False

        return True

    def is_adapted(self, filtration: Filtration):
        r"""Check if the stochastic process is adapted to a given filtration.

        See the Notes section below for the mathematical details.

        Parameters
        ----------
        filtration : Filtration
            The filtration to check adaptation against.

        Returns
        -------
        is_adapted : bool
            True if the stochastic process is adapted to the given filtration, False otherwise.

        Examples
        --------
        >>> from sigalg.core import RandomVariable, Time
        >>> from sigalg.processes import RandomWalk, StochasticProcess

        Generate a random walk of length `2`.

        >>> T = Time.discrete(start=0, stop=2)
        >>> X = RandomWalk.generate(mode="enum", p=0.7, initial_state=0, index=T)
        >>> print(X)  # doctest: +NORMALIZE_WHITESPACE
        Random walk 'X':
        t       0  1  2
        omega
        0      0  1  2
        1      0  1  0
        2      0 -1  0
        3      0 -1 -2

        Define a stochastic process `Y` for which each `Y[t]` is a function of `X[0]`, `X[1]`, ... , `X[t]`.

        >>> def f0(X: StochasticProcess) -> RandomVariable:
        ...     return X[0] + 1
        >>> def f1(X: StochasticProcess) -> RandomVariable:
        ...     return 2 * X[0] + X[1]
        >>> def f2(X: StochasticProcess) -> RandomVariable:
        ...     return X[2] - X[1] + X[0]
        >>> Y = X.transform(functions=[f0, f1, f2], name="Y")
        >>> print(Y)  # doctest: +NORMALIZE_WHITESPACE
        Stochastic process 'Y':
        t       0  1  2
        omega
        0      1  1  1
        1      1  1 -1
        2      1 -1  1
        3      1 -1 -1

        Check that `Y` is adapted to the natural filtration of `X`.

        >>> print(Y.is_adapted(filtration=X.natural_filtration))
        True

        Notes
        -----
        Let $X_t$ be a stochastic process with index set $T$ on a probability space $(\Omega, \mathcal{F}, P)$  and let $\mathcal{F}_t$ be a filtration of $\mathcal{F}$. The process $X_t$ is said to be *adapted* to the filtration $\mathcal{F}_t$ if for every $t \in T$, the random variable $X_t$ is $\mathcal{F}_t$-measurable.
        """
        from ...core.sigma_algebras.filtration import Filtration

        if self.data is None:
            raise ValueError("Data must be generated before checking adaptation.")
        if not isinstance(filtration, Filtration):
            raise TypeError("filtration must be an instance of Filtration.")
        if filtration.domain != self.domain:
            raise TypeError(
                "The domain of the filtration must match the domain of the process."
            )

        times = self.time & filtration.index

        if times is None:
            raise TypeError(
                "The time indices of the process and the filtration must have a non-empty intersection."
            )

        for t in times:
            if self[t].is_measurable(filtration[t]):
                continue
            else:
                return False

        return True

    # --------------------- plotting methods --------------------- #

    def plot_trajectories(
        self,
        ax: Axes = None,
        colors: list = None,
        plot_kwargs: dict = None,
        x_label: str | None = None,
        y_label: str | None = None,
        label: str | None = None,
        title: str = None,
    ):
        """Plot the trajectories of the stochastic process.

        Requires the data to be generated for the stochastic process. Only subclasses that implement data generation methods can use this method.

        Parameters
        ----------
        ax : Axes, default=None
            A matplotlib Axes object to plot on. If `None`, a new figure and axes will be created.
        colors : list, default=None
            A list of colors to use for the trajectories. If `None`, default matplotlib colors will be used.
        plot_kwargs : dict, default=None
            Additional keyword arguments to pass to the plotting function.
        x_label : str, default="time"
            Label for the x-axis.
        y_label : str | None, default=None
            Label for the y-axis. If `None`, a class-specific default will be used.
        label : str | None, default=None
            An optional label for the plot. We recommend that this is used only when the trajectories are a single color.
        title : str, default=None
            Title of the plot. If `None`, a default title will be generated.

        Returns
        -------
        ax : Axes
            The matplotlib Axes object with the plot.
        """
        if self.data is None:
            raise ValueError("Data must be generated before plotting trajectories.")

        columns = self.time.data
        n_trajectories = self.n_trajectories

        if ax is None:
            _, ax = plt.subplots()
            if title is None:
                title = f"{type(self)._str_name} '{self.name}'"
            if x_label is None:
                x_label = "t"
            if y_label is None:
                y_label = self._default_y_axis_label

        elif not isinstance(ax, Axes):
            raise TypeError("ax must be a matplotlib Axes object")

        if plot_kwargs is None:
            plot_kwargs = {}

        if colors is not None:
            if not isinstance(colors, list):
                raise ValueError("colors must be a list")
            if len(colors) == 1:
                colors = [colors[0]] * n_trajectories
            else:
                custom_cmap = LinearSegmentedColormap.from_list("custom_cmap", colors)
                if n_trajectories == 1:
                    colors = [custom_cmap(0)]
                else:
                    colors = [
                        custom_cmap(i / (n_trajectories - 1))
                        for i in range(n_trajectories)
                    ]

        for i, (_, row) in enumerate(self.data.iterrows()):
            if i > 0:
                label = None
            if colors is not None:
                ax.plot(columns, row, color=colors[i], **plot_kwargs, label=label)
            else:
                ax.plot(columns, row, **plot_kwargs, label=label)

        is_time_integer = self._integer_check(columns.values)
        is_trajectory_integer = self._integer_check(self.data.values.flatten())
        if is_time_integer:
            time_values = columns.values.astype(int)
            if len(time_values) <= 20:
                ax.set_xticks(time_values)
            else:
                ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        if is_trajectory_integer:
            ax.yaxis.set_major_locator(MaxNLocator(integer=True))

        if x_label is not None:
            ax.set_xlabel(x_label)
        if y_label is not None:
            ax.set_ylabel(y_label)
        if title is not None:
            ax.set_title(title)

        return ax

    def _integer_check(self, values):
        try:
            return np.allclose(values, np.round(values))
        except (TypeError, AttributeError):
            return False
