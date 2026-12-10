from abc import ABC, abstractmethod
import numpy as np
import math
import scipy
from mpmath import mp
import itertools as its

mp.dps = 80

from fresqcos.sources.sources import Source
from fresqcos.detectors.detectors import Detector
from fresqcos.receivers import Receiver
from fresqcos.channels.channels import Channel, FiberChannel

## Functions

def validate_probability(p: float, name: str = "p") -> float:
    """
    Validate that a probability is within the valid range [0, 1].

    Parameters
    ----------
    p : float
        The probability to validate.
    name : str, optional
        The name of the probability variable, by default "p".

    Returns
    -------
    float
        The validated probability.

    Raises
    ------
    ValueError
        If the probability is not in the valid range.
    """
    if not math.isfinite(p) or not 0 <= p <= 1:
        raise ValueError(f"{name} must be in [0, 1], got {p}")
    return p

def binary_shannon_entropy(x: float) -> float:
    """Calculate the binary Shannon entropy.

    Parameters
    ----------
        x : float
            The probability of the event.

    Returns
    -------
        binary_entropy : float
            The binary Shannon entropy of the event.
    """
    x = validate_probability(x, "binary_entropy")
    if x == 0 or x == 1:
        binary_entropy = 0
    else:
        binary_entropy = -x * math.log2(x) - (1 - x) * math.log2(1 - x)
    return binary_entropy


def no_x_event_i_time(x: float, i: int) -> float:
    """
    Calculate the probability of no event occurring in a given time interval.

    Parameters
    ----------
    x : float
        The probability of an event occurring in a given time interval.
    i : int
        The number of time intervals.

    Returns
    -------
    probability : float
        The probability of no event occurring in the given time interval.
    """
    probability = (1 - x) ** i
    return probability


## Protocols


class Protocol(ABC):
    "Abstract base class for quantum communication protocols."

    def __init__(
        self,
        source: Source,
        detector: Detector,
        channel: Channel,
        receiver: Receiver,
        correction_efficiency: float,
    ):
        """
        Initialize the Protocol class with the given parameters.

        Parameters
        ----------
        source : Source
            The source of the quantum states.
        detector : Detector
            The detector used to measure the quantum states.
        channel : Channel
            The channel through which the quantum states are transmitted.
        receiver : Receiver
            The receiver that processes the received quantum states.
        correction_efficiency : float
            The efficiency of the error correction process.
        """
        self.source = source
        self.detector = detector
        self.channel = channel
        self.receiver = receiver
        self.correction_efficiency = correction_efficiency


class BB84(Protocol):
    "Class representing the BB84 quantum key distribution protocol, assuñing that the Z basis is used to generate the key."

    def __init__(
        self,
        *,
        source: Source,
        detector: Detector,
        channel: Channel,
        receiver: Receiver,
        correction_efficiency: float, proba_z_basis: float
    ):
        """
        Initialize the BB84 protocol with the given parameters.

        Parameters
        ----------
        source : Source
            The source of the quantum states.
        detector : Detector
            The detector used to measure the quantum states.
        channel : Channel
            The channel through which the quantum states are transmitted.
        receiver : Receiver
            The receiver that processes the received quantum states.
        correction_efficiency : float
            The efficiency of the error correction process.
        proba_z_basis : float
            Probability for Alice and Bob to use the Z basis. In the assymptotic case, for the efficient version of the protocol, this can be equal to 1.
        """
        super()._init__(
            source, detector, channel, receiver, correction_efficiency, proba_z_basis)

    def transmittance_i_photon_state(self, i):

        return (
            1
            - (
                1
                - self.detector.efficiency
                * self.receiver.transmittance()
                * self.channel.transmittance()
                * self.source.optical_efficiency()
            )
            ** i
        )

    def yield_i_photon_state(self, i):
        return self.detector.background_rate() + self.transmittance_i_photon_state(
            i
        ) * (1 + self.detector.after_pulsing)

    def gain_i_photon_state(self, i):
        return self.yield_i_photon_state(i) * self.source.probability_sending_i_state(
            i
        )

    def overall_gain(self):
        gain = 0
        for i in range(0, 50):
            gain += self.gain_i_photon_state(i)
        return gain

    def quantum_bit_error_rate(self, i):
        return (
            1 / 2 * self.detector.background_rate()
            + (self.channel.detection_error + 1 / 2 * self.detector.after_pulsing)
            * self.transmittance_i_photon_state(i)
        ) / self.yield_i_photon_state(i)

    def overall_quantum_bit_error_rate(self):
        qber = 0
        for i in range(0, 50):
            qber += (
                self.quantum_bit_error_rate(i)
                * self.yield_i_photon_state(i)
                * self.source.probability_sending_i_state(i)
            )
        qber = qber / self.overall_gain()
        return qber


    ## Key rates


    def key_rate_decoy_state_inf_key(self):
        return (self.proba_z_basis**2)*(self.source.probability_sending_i_state(0) * self.detector.background_rate()+ self.source.probability_sending_i_state(1)* (self.yield_i_photon_state(1)* (1 - binary_shannon_entropy(self.quantum_bit_error_rate(1)))- self.overall_gain()*self.correction_efficiency* binary_shannon_entropy(self.overall_quantum_bit_error_rate())))

    def key_rate_no_decoy_state_inf_key(self):

        delta = (
            1
            - self.source.probability_sending_i_state(0)
            - self.source.probability_sending_i_state(1)
        ) / self.overall_gain()

        return (self.proba_z_basis**2)*self.overall_gain() * (
            (1 - delta)
            * (
                1
                - binary_shannon_entropy(
                    self.overall_quantum_bit_error_rate() / (1 - delta)
                )
            )
            - self.correction_efficiency
            * binary_shannon_entropy(self.overall_quantum_bit_error_rate())
        )


class BBM92_continuous_wave_pumped_source(Protocol):

    def __init__(
        self,
        *,
        source: Source,
        detector1: Detector,
        channel_1: FiberChannel,
        receiver1: Receiver,
        correction_efficiency: float,
        coincidence_time: float,
        proba_z_basis: float
        detector2: Optional[Detector] = None,
        channel_2: Optional[FiberChannel] = None,
        receiver2: Optional[Receiver] = None,
    ):
        """
        Assuming that the Z basis is used to generate te secret key.
        """

        self.source = source
        self.detector1 = detector1

        if detector2 is None:
            self.detector2 = detector1
        else:
            self.detector2 = detector2

        self.channel_1 = channel_1

        if channel_2 is None:
            self.channel_2 = channel_1
        else:
            self.channel_2 = channel_2

        self.receiver1 = receiver1

        if receiver2 is None:
            self.receiver2 = receiver1
        else:
            self.receiver2 = receiver2

        self.correction_efficiency = correction_efficiency

        self.coincidence_time = coincidence_time

    ## Overall detector error

    def overall_detector_error(self):
        return (self.channel_1.detection_error + self.channel_2.detection_error) / 2

    def heralding_efficiency(self, node):

        if node ==1:
            return (
                self.detector1.efficiency
                * self.receiver1.transmittance()
                * self.channel_1.transmittance()
                * self.source.optical_efficiency()
            )

        else:
            return (
                self.detector1.efficiency
                * self.receiver2.transmittance()
                * self.channel_2.transmittance()
                * self.source.optical_efficiency()
            )


    def true_coincidence_rate_i_n(self, i, n):
        return (
            self.heralding_efficiency(1)
            * self.heralding_efficiency(2)
            * no_x_event_i_time(self.heralding_efficiency(1), i - 1)
            * no_x_event_i_time(self.heralding_efficiency(2), i - 1)
            * no_x_event_i_time(self.heralding_efficiency(1) / 2, n - i)
            * no_x_event_i_time(self.heralding_efficiency(2) / 2, n - i)
            * no_x_event_i_time(self.detector1.background_rate() / 2, 1)
            * no_x_event_i_time(self.detector2.background_rate() / 2, 1)
        )

    def true_coincidence_rate_i(self, i):
        sum = 0
        for n in range(1, i + 1):
            sum = sum + self.true_coincidence_rate_i_n(n, i)
        return sum

    def true_coincidence_rate(self):
        sum = 0
        for i in range(1, 5):
            sum = sum + self.true_coincidence_rate_i(i) * self.source.probability_sending_i_state(i, self.coincidence_time)
        return sum / self.coincidence_time

    def miss_coincidence_i(self, i):
        return (
            no_x_event_i_time(self.heralding_efficiency(1), i)
            + no_x_event_i_time(self.heralding_efficiency(2), i)
            - no_x_event_i_time(self.heralding_efficiency(1), i)
            * no_x_event_i_time(self.heralding_efficiency(2), i)
            - no_x_event_i_time(self.heralding_efficiency(1), i)
            * (1 - no_x_event_i_time(self.heralding_efficiency(2), i))
            * self.detector1.background_rate()
            - no_x_event_i_time(self.heralding_efficiency(2), i)
            * (1 - no_x_event_i_time(self.heralding_efficiency(1), i))
            * self.detector2.background_rate()
            - no_x_event_i_time(self.heralding_efficiency(1), i)
            * no_x_event_i_time(self.heralding_efficiency(2), i)
            * self.detector1.background_rate()
            * self.detector2.background_rate()
        )

    def miss_coincidence(self):
        sum = 0
        for i in range(1, 5):
            sum = sum + self.miss_coincidence_i(
                i
            ) * self.source.probability_sending_i_state(i, self.coincidence_time)
        return sum

    def accidental_coincidence_rate(self):

        return (
            1
            - self.true_coincidence_rate() * self.coincidence_time
            - self.miss_coincidence()
            - self.source.probability_sending_i_state(0, self.coincidence_time)
            * (1 - self.detector1.background_rate() * self.detector2.background_rate())
        ) / self.coincidence_time

    def measured_coincidence_rate(self):

        return (
            self.source.coincidence_window_efficiency(self.coincidence_time)
            * self.true_coincidence_rate()
            + self.accidental_coincidence_rate()
        )

    def coincidence_error_rate(self):

        return (
            self.source.coincidence_window_efficiency(self.coincidence_time)
            * self.true_coincidence_rate()
            * self.overall_detector_error()
            + self.accidental_coincidence_rate() / 2
        )

    def qber(self):

        return self.coincidence_error_rate() / self.measured_coincidence_rate()


    ## Key rate


    def key_rate(self):
        return (self.proba_z_basis**2)*(self.measured_coincidence_rate() / 2) * (1- binary_shannon_entropy(self.qber())- self.correction_efficiency * binary_shannon_entropy(self.qber()))







































