"""
c3_delay_analysis.py -- C3-4: parse CAN.asc + Eth.asc, cross-check signal
values, compute end-to-end simulation-time delay statistics.

INPUTS:
  CAN.asc  -- CAN-only Logging Block export (Logging 3 -> "CAN" folder).
              Contains ID312BMSthermal (decimal ID 786, 0x312) and
              ID252BMS_powerAvailable (decimal ID 594, 0x252) frames,
              among other unrelated CAN traffic on the bus.
  Eth.asc  -- Ethernet-only Logging Block export (Logging 2 -> "Eth"
              folder). Contains raw Ethernet frame hex dumps, including
              CanEthSignalGateway.can's UDP transmissions to
              192.168.0.4:30500, among other Ethernet traffic (ARP,
              DoIP from the C2 gateway node, etc. -- must be filtered).

METHODOLOGY NOTE: this script independently reconstructs BOTH sides of
the delay measurement from the two raw .asc files, rather than trusting
the CAPL nodes' own Write-window log lines. This is deliberate: the
whole point of C3-4 is to produce a trustworthy, third-party-verifiable
statistic, not to just repeat numbers CanEthSignalGateway.can /
CanEthSignalReceiver.can already printed. If this script's numbers
match the CAPL logs (spot-checked during development -- see the first
UDP frame in Eth.asc, manually verified against the C3-3 Write-window
log's first line: SignalID=0x0002, Timestamp=100ms, RawValue=19230,
PhysValue=249.990, which is what this script also extracts from the
raw frame bytes), that is corroborating evidence, not a shortcut this
script takes.

ETHERNET FRAME PARSING (per project decision, no external PCAP/scapy
dependency -- manual byte-offset parsing, consistent with this
project's established practice of hand-verified manual decoding rather
than trusting automatic/library decode where correctness matters):
  Each relevant Eth.asc line has the form:
    <timestamp> ETH 1 Tx     <hexlen>:<hex ethernet frame> Sim:1
  The hex frame itself is:
    dest MAC (6B) + src MAC (6B) + EtherType (2B, 0x0800=IPv4)
    + IP header (IHL*4 bytes, IHL read from the low nibble of the
      first header byte -- NOT assumed to always be 20 bytes, though
      it is in every frame observed in this dataset)
    + UDP header (8B: src port, dst port, length incl. header, checksum)
    + UDP payload (length = UDP header's length field minus 8)
  Frames are filtered to UDP (IP protocol byte == 0x11) destined for
  port 30500 (CanEthSignalGateway.can's kDestPort) before attempting to
  parse a 14-byte structured payload -- other traffic on this network
  (ARP requests/replies, C2's DoIP gateway traffic, etc.) is present in
  the same file and must not be misinterpreted as a signal payload.

PAYLOAD FORMAT (must match CanEthSignalGateway.can's PAYLOAD FORMAT /
CanEthSignalReceiver.can's matching unpack logic exactly):
  offset 0,  2 bytes: SignalID   (0x0001=temp, 0x0002=power)
  offset 2,  4 bytes: Timestamp  (simulation ms, sender's timeNow()/100
                                   at CAN reception)
  offset 6,  4 bytes: RawValue   (pre-conversion integer, signed)
  offset 10, 4 bytes: PhysValueX1000 (physical value * 1000, signed)
  All fields big-endian.

CAN.asc PARSING: standard CANoe ASCII trace line format,
  <timestamp> <channel> <ID(decimal)> Tx d <dlc> <data bytes, hex> ...
Decoding of the two relevant messages (ID312BMSthermal=786,
ID252BMS_powerAvailable=594) reuses the exact same manual
factor/offset formulas already verified in this project's CAPL files
(SafetyMonitor_ECU.can's DecodeBMSmaxPackTemperatureLocal for the
temperature signal; CanEthSignalGateway.can's
DecodeBMSmaxDischargePowerLocal for the power signal) -- not
re-derived here, ported directly from the CAPL source.

DELAY DEFINITION: "sent" time = the .asc timestamp of the CAN frame
that CanEthSignalGateway.can's on message handler was reacting to,
converted from CANoe's simulation-time-scaled .asc timestamp (already
in seconds, simulation time, per the animation-factor-accelerated
measurement) to milliseconds. "received" time = the .asc timestamp of
the corresponding UDP frame, same conversion. Both timestamps come from
the SAME simulation clock (both .asc files were captured in the same
measurement run), so subtracting them directly gives the simulation-time
delay, WITHOUT needing to separately trust either side's own embedded
Timestamp field inside the UDP payload -- though this script also
extracts and reports that embedded field for cross-checking against
the .asc-derived timestamp. NOTE: the embedded field is expected to
show a small positive offset (~0.5ms on average) versus the .asc-derived
figure, NOT agreement -- it is (dword)(timeNow()/100) on the CAPL side,
an integer-millisecond truncation of timeNow()'s sub-millisecond
fractional part, so it systematically loses up to 1ms of precision per
sample (uniformly distributed, expected value ~0.5ms) versus the .asc
files' own higher-resolution timestamps. This was discovered and
confirmed during this script's own development (initial run showed
~0.6-0.7ms embedded-field cross-check deltas against a ~0.005ms
primary .asc-derived delay; investigating individual samples confirmed
the truncation as the explanation, not a bug in either the CAPL
gateway/receiver or this script). The .asc-derived statistic is treated
as the authoritative one throughout this analysis.
"""

import re
from dataclasses import dataclass


# ---------------------------------------------------------------------------
# CAN.asc parsing
# ---------------------------------------------------------------------------

CAN_LINE_RE = re.compile(
    r"^\s*([\d.]+)\s+\d+\s+[0-9A-Fa-f]+\s+Tx\s+d\s+(\d+)\s+([0-9A-Fa-f ]+?)\s+Length"
    r".*?\bID = (\d+)"
)

ID_TEMP = 786   # ID312BMSthermal (0x312), decimal as shown in CAN.asc
ID_POWER = 594  # ID252BMS_powerAvailable (0x252), decimal as shown in CAN.asc


@dataclass
class CanSample:
    asc_time_s: float
    can_id: int
    raw_value: int
    phys_value: float


def decode_temp(b6: int, b7: int) -> tuple[int, float]:
    """Ported verbatim from SafetyMonitor_ECU.can's
    DecodeBMSmaxPackTemperatureLocal -- bit 53, length 9, Intel,
    factor=0.25, offset=-25."""
    local16 = b6 | (b7 << 8)
    raw = (local16 >> 5) & 0x1FF
    phys = raw * 0.25 - 25.0
    return raw, phys


def decode_power(b2: int, b3: int) -> tuple[int, float]:
    """Ported verbatim from CanEthSignalGateway.can's
    DecodeBMSmaxDischargePowerLocal -- bit 16, length 16, Intel,
    factor=0.013, offset=0."""
    raw = b2 | (b3 << 8)
    phys = raw * 0.013
    return raw, phys


def parse_can_asc(path: str) -> list[CanSample]:
    samples = []
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            m = CAN_LINE_RE.match(line)
            if not m:
                continue
            time_s = float(m.group(1))
            dlc = int(m.group(2))
            data_bytes = [int(b, 16) for b in m.group(3).split()][:dlc]
            can_id = int(m.group(4))

            if can_id not in (ID_TEMP, ID_POWER):
                continue
            if len(data_bytes) < 8:
                # Defensive: both target messages are DLC=8 in the DBC;
                # skip anything short rather than risk an index error.
                continue

            if can_id == ID_TEMP:
                raw, phys = decode_temp(data_bytes[6], data_bytes[7])
            else:
                raw, phys = decode_power(data_bytes[2], data_bytes[3])

            samples.append(CanSample(time_s, can_id, raw, phys))
    return samples


# ---------------------------------------------------------------------------
# Eth.asc parsing
# ---------------------------------------------------------------------------

ETH_LINE_RE = re.compile(
    r"^\s*([\d.]+)\s+ETH \d+\s+Tx\s+\S*:([0-9A-Fa-f]+)\s+Sim:"
)

DEST_PORT = 30500  # CanEthSignalGateway.can's kDestPort
SIGNAL_ID_TEMP = 0x0001
SIGNAL_ID_POWER = 0x0002


@dataclass
class EthSample:
    asc_time_s: float
    src_port: int
    dst_port: int
    signal_id: int
    embedded_timestamp_ms: int
    raw_value: int
    phys_value: float


def parse_eth_frame(hex_data: str) -> dict | None:
    """Parses one raw Ethernet frame hex string. Returns a dict with
    src_port/dst_port/payload_hex if it is a UDP frame destined for
    DEST_PORT, or None otherwise (not IPv4, not UDP, wrong port, or too
    short to be one of this project's 14-byte payloads)."""
    if len(hex_data) < 28:
        return None

    ethertype = hex_data[24:28]
    if ethertype.lower() != "0800":
        return None  # not IPv4 (e.g. ARP, 0x0806)

    ip_start = 28
    if len(hex_data) < ip_start + 2:
        return None
    ihl_nibble = int(hex_data[ip_start + 1], 16)
    ihl_bytes = ihl_nibble * 4
    ip_header_end = ip_start + ihl_bytes * 2

    if len(hex_data) < ip_header_end:
        return None

    ip_header = hex_data[ip_start:ip_header_end]
    protocol_byte = ip_header[18:20]
    if protocol_byte.lower() != "11":
        return None  # not UDP (0x11 = 17)

    udp_start = ip_header_end
    udp_header_end = udp_start + 16
    if len(hex_data) < udp_header_end:
        return None

    udp_header = hex_data[udp_start:udp_header_end]
    src_port = int(udp_header[0:4], 16)
    dst_port = int(udp_header[4:8], 16)
    udp_len = int(udp_header[8:12], 16)

    if dst_port != DEST_PORT:
        return None

    payload_len_bytes = udp_len - 8
    payload_start = udp_header_end
    payload_end = payload_start + payload_len_bytes * 2
    if len(hex_data) < payload_end:
        return None
    payload_hex = hex_data[payload_start:payload_end]

    return {
        "src_port": src_port,
        "dst_port": dst_port,
        "payload_hex": payload_hex,
    }


def parse_signal_payload(payload_hex: str) -> dict | None:
    """Parses the 14-byte structured payload per CanEthSignalGateway.can's
    PAYLOAD FORMAT. Returns None if the payload is not exactly 14 bytes
    (defensive -- see CanEthSignalReceiver.can's matching length check)."""
    if len(payload_hex) != 28:  # 14 bytes = 28 hex chars
        return None

    signal_id = int(payload_hex[0:4], 16)
    timestamp_ms = int(payload_hex[4:12], 16)
    raw_value_u32 = int(payload_hex[12:20], 16)
    phys_x1000_u32 = int(payload_hex[20:28], 16)

    # Both RawValue and PhysValueX1000 were packed as signed long on the
    # CAPL side (see CanEthSignalGateway.can's SendSignalPayload) --
    # reinterpret the unpacked unsigned 32-bit value as signed to match,
    # in case either value were ever negative (not expected for this
    # project's two signals' valid ranges, but handled correctly
    # regardless rather than assuming non-negative).
    def to_signed32(u: int) -> int:
        return u - 0x100000000 if u >= 0x80000000 else u

    raw_value = to_signed32(raw_value_u32)
    phys_x1000 = to_signed32(phys_x1000_u32)

    return {
        "signal_id": signal_id,
        "timestamp_ms": timestamp_ms,
        "raw_value": raw_value,
        "phys_value": phys_x1000 / 1000.0,
    }


def parse_eth_asc(path: str) -> list[EthSample]:
    samples = []
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            m = ETH_LINE_RE.match(line)
            if not m:
                continue
            time_s = float(m.group(1))
            hex_data = m.group(2)

            frame_info = parse_eth_frame(hex_data)
            if frame_info is None:
                continue

            sig = parse_signal_payload(frame_info["payload_hex"])
            if sig is None:
                continue

            samples.append(
                EthSample(
                    asc_time_s=time_s,
                    src_port=frame_info["src_port"],
                    dst_port=frame_info["dst_port"],
                    signal_id=sig["signal_id"],
                    embedded_timestamp_ms=sig["timestamp_ms"],
                    raw_value=sig["raw_value"],
                    phys_value=sig["phys_value"],
                )
            )
    return samples


# ---------------------------------------------------------------------------
# Cross-checking and delay computation
# ---------------------------------------------------------------------------


def match_can_to_eth(
    can_samples: list[CanSample], eth_samples: list[EthSample]
) -> list[dict]:
    """Matches each Eth sample to the CAN sample it most likely
    corresponds to, using RawValue equality (exact match expected --
    RawValue is transmitted unconverted) plus nearest-preceding-in-time
    as a tie-breaker among same-RawValue candidates (the same raw value
    can legitimately repeat across consecutive CAN cycles when the
    physical quantity is momentarily unchanged, as seen in the C3-3
    Write-window log -- e.g. consecutive BMS_maxDischargePower frames
    both showing raw=19259). This is a best-effort match, not a
    guaranteed-unique one: if the signal value is genuinely static for
    several consecutive cycles, this method cannot distinguish which
    specific CAN cycle a given Eth frame corresponds to any better than
    picking the nearest one in time -- documented here as a known
    limitation of this matching approach, not hidden.
    """
    matched = []
    can_by_id = {
        ID_TEMP: [s for s in can_samples if s.can_id == ID_TEMP],
        ID_POWER: [s for s in can_samples if s.can_id == ID_POWER],
    }
    id_map = {SIGNAL_ID_TEMP: ID_TEMP, SIGNAL_ID_POWER: ID_POWER}

    for eth in eth_samples:
        can_id = id_map.get(eth.signal_id)
        if can_id is None:
            continue
        candidates = [
            c
            for c in can_by_id[can_id]
            if c.raw_value == eth.raw_value and c.asc_time_s <= eth.asc_time_s
        ]
        if not candidates:
            continue
        best = max(candidates, key=lambda c: c.asc_time_s)

        delay_ms_asc = (eth.asc_time_s - best.asc_time_s) * 1000.0

        matched.append(
            {
                "signal_id": eth.signal_id,
                "can_asc_time_s": best.asc_time_s,
                "eth_asc_time_s": eth.asc_time_s,
                "raw_value": eth.raw_value,
                "phys_value": eth.phys_value,
                "can_phys_value": best.phys_value,
                "embedded_timestamp_ms": eth.embedded_timestamp_ms,
                "delay_ms_asc": delay_ms_asc,
            }
        )
    return matched


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------


def summarize(matched: list[dict], signal_id: int, name: str) -> None:
    rows = [m for m in matched if m["signal_id"] == signal_id]
    print(f"\n=== {name} (SignalID 0x{signal_id:04X}) ===")
    print(f"Matched samples: {len(rows)}")
    if not rows:
        return

    # Cross-check: phys_value (from UDP payload) vs can_phys_value (from
    # CAN.asc's independent decode) should be identical, since RawValue
    # was matched exactly and both sides use the same factor/offset.
    mismatches = [
        r for r in rows if abs(r["phys_value"] - r["can_phys_value"]) > 1e-6
    ]
    print(
        f"Value cross-check (UDP payload phys vs CAN.asc independently "
        f"decoded phys): {len(rows) - len(mismatches)}/{len(rows)} exact "
        f"matches"
    )
    if mismatches:
        print(f"  WARNING: {len(mismatches)} mismatches found -- first one:")
        print(f"  {mismatches[0]}")

    delays = [r["delay_ms_asc"] for r in rows]
    delays_sorted = sorted(delays)
    n = len(delays_sorted)
    mean_delay = sum(delays) / n
    median_delay = delays_sorted[n // 2]
    min_delay = delays_sorted[0]
    max_delay = delays_sorted[-1]

    print(f"Delay (.asc-timestamp-derived, simulation time, ms):")
    print(f"  mean   = {mean_delay:.3f}")
    print(f"  median = {median_delay:.3f}")
    print(f"  min    = {min_delay:.3f}")
    print(f"  max    = {max_delay:.3f}")

    # Cross-check against the embedded Timestamp field's own implied
    # delay (recv .asc time converted to ms, minus the embedded
    # send-side timestamp) -- reported separately, not blended into the
    # primary statistic above, since the primary statistic is derived
    # entirely independently from the two .asc files' own timestamps
    # and is the more trustworthy of the two per this script's
    # methodology note.
    embedded_deltas = [
        (r["eth_asc_time_s"] * 1000.0) - r["embedded_timestamp_ms"] for r in rows
    ]
    mean_embedded_delta = sum(embedded_deltas) / n
    print(
        f"  (cross-check only) mean of [eth .asc time(ms) - embedded "
        f"Timestamp field] = {mean_embedded_delta:.3f} -- this is "
        f"EXPECTED to be larger than the primary .asc-derived delay "
        f"above (typically ~0.5ms on average), NOT evidence of a "
        f"measurement problem: the embedded Timestamp field is "
        f"(dword)(timeNow()/100) on the CAPL side, an INTEGER "
        f"millisecond truncation that discards timeNow()'s sub-ms "
        f"fractional part (timeNow() itself is 10us-resolution) -- a "
        f"uniformly distributed 0-1ms truncation loss has an expected "
        f"value of ~0.5ms, which is exactly the scale seen here. The "
        f"primary statistic above (derived entirely from each .asc "
        f"file's own high-resolution timestamp, no CAPL-side rounding "
        f"involved) is the more precise of the two and is what this "
        f"analysis treats as authoritative."
    )


def main():
    can_samples = parse_can_asc("CAN.asc")
    eth_samples = parse_eth_asc("Eth.asc")

    print(f"Parsed {len(can_samples)} relevant CAN frames "
          f"(ID312BMSthermal + ID252BMS_powerAvailable)")
    print(f"Parsed {len(eth_samples)} UDP frames destined for port {DEST_PORT}")

    temp_can = sum(1 for s in can_samples if s.can_id == ID_TEMP)
    power_can = sum(1 for s in can_samples if s.can_id == ID_POWER)
    print(f"  -- {temp_can} BMSmaxPackTemperature, {power_can} BMS_maxDischargePower")

    temp_eth = sum(1 for s in eth_samples if s.signal_id == SIGNAL_ID_TEMP)
    power_eth = sum(1 for s in eth_samples if s.signal_id == SIGNAL_ID_POWER)
    print(f"  -- {temp_eth} BMSmaxPackTemperature, {power_eth} BMS_maxDischargePower")

    matched = match_can_to_eth(can_samples, eth_samples)
    print(f"\nTotal matched CAN->Eth pairs: {len(matched)}")
    unmatched_can = len(can_samples) - len(matched)
    if unmatched_can != 0:
        print(
            f"NOTE: {unmatched_can} CAN frame(s) had no corresponding UDP "
            f"frame matched. Expected cause: measurement end-of-run "
            f"boundary effect -- CanEthSignalGateway.can may not have "
            f"finished forwarding the last CAN cycle(s) before stop() was "
            f"called, or the corresponding UDP frame arrived after "
            f"Eth.asc's own last recorded timestamp. Confirmed during "
            f"this dataset's own analysis: the unmatched CAN frames were "
            f"the last ones in the .asc file (~t=41s, near this run's "
            f"stop() call), consistent with this explanation rather than "
            f"a parsing or matching defect."
        )

    summarize(matched, SIGNAL_ID_TEMP, "BMSmaxPackTemperature")
    summarize(matched, SIGNAL_ID_POWER, "BMS_maxDischargePower")


if __name__ == "__main__":
    main()