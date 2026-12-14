import json

import pytest
from loguru import logger

from tau2.data_model.message import ToolCall, ToolMessage
from tau2.domains.airline.data_model import (
    Flight,
    FlightDateStatusAvailable,
    FlightDB,
    FlightInfo,
    GiftCard,
    Passenger,
    Payment,
)
from tau2.domains.airline.environment import get_environment
from tau2.environment.environment import Environment


@pytest.fixture
def airline_db() -> FlightDB:
    return FlightDB(
        flights={
            "HAT001": {
                "flight_number": "HAT001",
                "origin": "PHL",
                "destination": "LGA",
                "scheduled_departure_time_est": "06:00:00",
                "scheduled_arrival_time_est": "07:00:00",
                "dates": {
                    "2024-05-14": {"status": "cancelled"},
                    "2024-05-15": {
                        "status": "landed",
                        "actual_departure_time_est": "2024-05-15T06:04:00",
                        "actual_arrival_time_est": "2024-05-15T07:30:00",
                    },
                    "2024-05-16": {
                        "status": "available",
                        "available_seats": {
                            "basic_economy": 16,
                            "economy": 10,
                            "business": 13,
                        },
                        "prices": {
                            "basic_economy": 87,
                            "economy": 122,
                            "business": 471,
                        },
                    },
                },
            },
            "HAT002": {
                "flight_number": "HAT002",
                "origin": "LGA",
                "destination": "LAX",
                "scheduled_departure_time_est": "08:00:00",
                "scheduled_arrival_time_est": "09:00:00",
                "dates": {
                    "2024-05-16": {
                        "status": "available",
                        "available_seats": {
                            "basic_economy": 16,
                            "economy": 10,
                            "business": 13,
                        },
                        "prices": {
                            "basic_economy": 87,
                            "economy": 122,
                            "business": 471,
                        },
                    },
                },
            },
        },
        users={
            "mia_li_3668": {
                "user_id": "mia_li_3668",
                "name": {"first_name": "Mia", "last_name": "Li"},
                "address": {
                    "address1": "975 Sunset Drive",
                    "address2": "Suite 217",
                    "city": "Austin",
                    "country": "USA",
                    "state": "TX",
                    "zip": "78750",
                },
                "email": "mia.li3818@example.com",
                "dob": "1990-04-05",
                "payment_methods": {
                    "credit_card_4421486": {
                        "source": "credit_card",
                        "brand": "visa",
                        "last_four": "7447",
                        "id": "credit_card_4421486",
                    },
                    "certificate_4856383": {
                        "source": "certificate",
                        "amount": 100,
                        "id": "certificate_4856383",
                    },
                },
                "saved_passengers": [
                    {"first_name": "Amelia", "last_name": "Ahmed", "dob": "1957-03-21"}
                ],
                "membership": "gold",
                "reservations": ["NO6JO3", "AIXC49", "HKEG34"],
            }
        },
        reservations={
            "4WQ150": {
                "reservation_id": "4WQ150",
                "user_id": "mia_li_3668",
                "origin": "PHL",
                "destination": "LGA",
                "flight_type": "one_way",
                "cabin": "economy",
                "flights": [
                    {
                        "origin": "PHL",
                        "destination": "LGA",
                        "flight_number": "HAT001",
                        "date": "2024-05-16",
                        "price": 122,
                    },
                ],
                "passengers": [
                    {"first_name": "Chen", "last_name": "Jackson", "dob": "1956-07-07"},
                    {"first_name": "Raj", "last_name": "Smith", "dob": "1967-04-01"},
                ],
                "payment_history": [
                    {"payment_id": "credit_card_4421486", "amount": 500}
                ],
                "created_at": "2024-05-02T03:10:19",
                "total_baggages": 5,
                "nonfree_baggages": 0,
                "insurance": "no",
            }
        },
    )


@pytest.fixture
def environment(airline_db: FlightDB) -> Environment:
    """ """
    environment = get_environment(airline_db)
    return environment


@pytest.fixture
def reservation_call() -> ToolCall:
    return ToolCall(
        id="0",
        name="book_reservation",
        arguments={
            "user_id": "mia_li_3668",
            "origin": "PHL",
            "destination": "LGA",
            "flight_type": "one_way",
            "cabin": "economy",
            "flights": [FlightInfo(flight_number="HAT001", date="2024-05-16")],
            "passengers": [
                Passenger(first_name="Noah", last_name="Brown", dob="1990-01-01")
            ],
            "payment_methods": [Payment(payment_id="credit_card_4421486", amount=122)],
            "total_baggages": 2,
            "nonfree_baggages": 0,
            "insurance": "no",
        },
    )


def test_book_reservation(environment: Environment, reservation_call: ToolCall):
    response = environment.get_response(reservation_call)
    # Check reservation is booked successfully
    assert not response.error
    # Change ammount and check for error
    reservation_call.arguments["payment_methods"][0].amount = 121
    response = environment.get_response(reservation_call)
    assert response.error


@pytest.fixture
def cancel_reservation_call():
    return ToolCall(
        id="1",
        name="cancel_reservation",
        arguments={"reservation_id": "4WQ150"},
    )


def test_cancel_reservation(
    environment: Environment, cancel_reservation_call: ToolCall
):
    response = environment.get_response(cancel_reservation_call)
    # Check reservation is cancelled successfully
    assert not response.error
    cancelled_reservation = environment.tools.get_reservation_details(
        cancel_reservation_call.arguments["reservation_id"]
    )
    assert cancelled_reservation.status == "cancelled"
    # Check that the refunds are added to the payment history
    assert len(cancelled_reservation.payment_history) == 2
    assert (
        cancelled_reservation.payment_history[1].amount
        == -cancelled_reservation.payment_history[0].amount
    )


@pytest.fixture
def reservation_details_call():
    return ToolCall(
        id="2",
        name="get_reservation_details",
        arguments={"reservation_id": "4WQ150"},
    )


def test_get_reservation_details(
    environment: Environment, reservation_details_call: ToolCall
):
    response = environment.get_response(reservation_details_call)
    assert not response.error
    # Check that it returns error if no reservation is found
    reservation_details_call.arguments["reservation_id"] = "NONEXISTENT"
    response = environment.get_response(reservation_details_call)
    assert response.error


@pytest.fixture
def user_details_call():
    return ToolCall(
        id="3",
        name="get_user_details",
        arguments={"user_id": "mia_li_3668"},
    )


def test_get_user_details(environment: Environment, user_details_call: ToolCall):
    response = environment.get_response(user_details_call)
    assert not response.error
    # Check that it returns error if no user is found
    user_details_call.arguments["user_id"] = "NONEXISTENT"
    response = environment.get_response(user_details_call)
    assert response.error


@pytest.fixture
def list_all_airports_call():
    return ToolCall(
        id="4",
        name="list_all_airports",
        arguments={},
    )


def test_list_all_airports(environment: Environment, list_all_airports_call: ToolCall):
    response = environment.get_response(list_all_airports_call)
    assert not response.error


@pytest.fixture
def search_direct_flight_call():
    return ToolCall(
        id="5",
        name="search_direct_flight",
        arguments={"origin": "PHL", "destination": "LGA", "date": "2024-05-16"},
    )


def test_search_direct_flight(
    environment: Environment, search_direct_flight_call: ToolCall
):
    response = environment.get_response(search_direct_flight_call)
    assert not response.error
    assert len(json.loads(response.content)) == 1
    # check that if there is no flight available, it no flights are found
    search_direct_flight_call.arguments["date"] = "2024-05-17"
    response = environment.get_response(search_direct_flight_call)
    assert len(json.loads(response.content)) == 0


@pytest.fixture
def search_onestop_flight_call():
    return ToolCall(
        id="6",
        name="search_onestop_flight",
        arguments={"origin": "PHL", "destination": "LAX", "date": "2024-05-16"},
    )


def test_search_onestop_flight(
    environment: Environment, search_onestop_flight_call: ToolCall
):
    response = environment.get_response(search_onestop_flight_call)
    assert not response.error
    assert len(json.loads(response.content)) == 1
    # check that if there is no flight available, it returns an error
    search_onestop_flight_call.arguments["date"] = "2024-05-17"
    response = environment.get_response(search_onestop_flight_call)
    assert len(json.loads(response.content)) == 0


@pytest.fixture
def send_certificate_call():
    return ToolCall(
        id="7",
        name="send_certificate",
        arguments={"user_id": "mia_li_3668", "amount": 100},
    )


def test_send_certificate(environment: Environment, send_certificate_call: ToolCall):
    response = environment.get_response(send_certificate_call)
    assert not response.error
    # check that the certificate is sent successfully
    user_details = environment.use_tool("get_user_details", user_id="mia_li_3668")
    assert user_details.payment_methods["certificate_3221322"].amount == 100


@pytest.fixture
def transfer_to_human_agents_call():
    return ToolCall(
        id="8",
        name="transfer_to_human_agents",
        arguments={"summary": "The user wants to cancel the reservation."},
    )


def test_transfer_to_human_agents(
    environment: Environment, transfer_to_human_agents_call: ToolCall
):
    response = environment.get_response(transfer_to_human_agents_call)
    assert not response.error


@pytest.fixture
def update_reservation_baggages_call():
    return ToolCall(
        id="9",
        name="update_reservation_baggages",
        arguments={
            "reservation_id": "4WQ150",
            "total_baggages": 2,
            "nonfree_baggages": 2,
            "payment_id": "credit_card_4421486",
        },
    )


def test_update_reservation_baggages(
    environment: Environment, update_reservation_baggages_call: ToolCall
):
    response = environment.get_response(update_reservation_baggages_call)
    logger.info(response.model_dump_json(indent=4))
    assert not response.error
    # Check that reservation was updated successfully
    reservation = environment.tools.get_reservation_details(
        update_reservation_baggages_call.arguments["reservation_id"]
    )
    assert reservation.total_baggages == 2
    assert reservation.nonfree_baggages == 2
    # Check that payment was updated successfully
    assert reservation.payment_history[-1].amount == 100
    # Change to certificate and check for error
    update_reservation_baggages_call.arguments["payment_id"] = "certificate_4856383"
    response = environment.get_response(update_reservation_baggages_call)
    assert response.error


@pytest.fixture
def update_reservation_flights_call():
    return ToolCall(
        id="10",
        name="update_reservation_flights",
        arguments={
            "reservation_id": "4WQ150",
            "cabin": "basic_economy",
            "flights": [FlightInfo(flight_number="HAT001", date="2024-05-16")],
            "payment_id": "credit_card_4421486",
        },
    )


def test_update_reservation_flights(
    environment: Environment, update_reservation_flights_call: ToolCall
):
    response = environment.get_response(update_reservation_flights_call)
    assert not response.error
    # Check that reservation is updated successfully
    reservation = environment.tools.get_reservation_details(
        update_reservation_flights_call.arguments["reservation_id"]
    )
    assert reservation.cabin == "basic_economy"
    # Check that payment was updated successfully
    assert reservation.payment_history[-1].amount == -70


@pytest.fixture
def update_reservation_passengers_call():
    return ToolCall(
        id="11",
        name="update_reservation_passengers",
        arguments={
            "reservation_id": "4WQ150",
            "passengers": [
                Passenger(first_name="John", last_name="Doe", dob="1956-07-07"),
                Passenger(first_name="Jane", last_name="Doe", dob="1967-04-01"),
            ],
        },
    )


def test_update_reservation_passengers(
    environment: Environment, update_reservation_passengers_call: ToolCall
):
    response = environment.get_response(update_reservation_passengers_call)
    assert not response.error
    # Check that reservation is updated successfully
    reservation = environment.tools.get_reservation_details(
        update_reservation_passengers_call.arguments["reservation_id"]
    )
    assert len(reservation.passengers) == 2
    assert reservation.passengers[0].first_name == "John"
    assert reservation.passengers[0].last_name == "Doe"
    assert reservation.passengers[0].dob == "1956-07-07"
    assert reservation.passengers[1].first_name == "Jane"
    assert reservation.passengers[1].last_name == "Doe"
    assert reservation.passengers[1].dob == "1967-04-01"
    # Check that update is not possible if number of passengers does not match
    update_reservation_passengers_call.arguments["passengers"].append(
        Passenger(first_name="Jim", last_name="Beam", dob="1978-05-03")
    )
    response = environment.get_response(update_reservation_passengers_call)
    assert response.error


@pytest.fixture
def calculate_call():
    return ToolCall(
        id="12",
        name="calculate",
        arguments={"expression": "1 + 1"},
    )


def test_calculate(environment: Environment, calculate_call: ToolCall):
    response = environment.get_response(calculate_call)
    assert isinstance(response, ToolMessage)
    logger.info(response.content)
    assert response.content == "2.0"


if __name__ == "__main__":
    pass
    # test_book_reservation()
    # test_cancel_reservation()
    # test_get_reservation_details()
    # test_get_user_details()
    # test_list_all_airports()
    # test_search_direct_flight()
    # test_search_onestop_flight()
    # test_send_certificate()
    # test_transfer_to_human_agents()
    # test_update_reservation_baggages()
    # test_update_reservation_flights()
    # test_update_reservation_passengers()


def test_spoken_ids_write_canonical_reservation(environment, reservation_call):
    reservation_call.arguments["user_id"] = " MÍA_LI_3668 "
    reservation_call.arguments["flights"][0].flight_number = "hat001"
    response = environment.get_response(reservation_call)
    assert not response.error
    reservation = json.loads(response.content)
    assert reservation["user_id"] == "mia_li_3668"
    assert reservation["flights"][0]["flight_number"] == "HAT001"
    response = environment.get_response(
        ToolCall(
            id="update",
            name="update_reservation_flights",
            arguments={
                "reservation_id": reservation["reservation_id"].lower(),
                "cabin": "economy",
                "flights": [{"flight_number": "hat001", "date": "2024-05-16"}],
                "payment_id": "credit_card_4421486",
            },
        )
    )
    assert not response.error
    updated = json.loads(response.content)
    assert updated["flights"] == reservation["flights"]


def test_folded_identifier_ambiguity_and_exact_precedence():
    from tau2.domains.airline.tools import _resolve_key_folded

    mapping = {"José": 1, "Jose": 2}
    assert _resolve_key_folded(mapping, "José") == "José"
    assert _resolve_key_folded(mapping, "JOSE") is None
    assert _resolve_key_folded({"HAT001": 1}, " hat001 ") == "HAT001"
    assert _resolve_key_folded({"HAT001": 1}, "HAT002") is None


def test_cancel_reservation_twice_rejected(
    environment: Environment, cancel_reservation_call: ToolCall
):
    first = environment.get_response(cancel_reservation_call)
    assert not first.error
    reservation = environment.tools.get_reservation_details("4WQ150")
    assert reservation.status == "cancelled"
    assert len(reservation.payment_history) == 2

    second = environment.get_response(cancel_reservation_call)
    assert second.error
    assert "Cancelled reservation" in second.content
    reservation_after = environment.tools.get_reservation_details("4WQ150")
    assert len(reservation_after.payment_history) == 2


def test_update_cancelled_reservation_rejected(
    environment: Environment,
    cancel_reservation_call: ToolCall,
    update_reservation_baggages_call: ToolCall,
    update_reservation_flights_call: ToolCall,
    update_reservation_passengers_call: ToolCall,
):
    user = environment.tools.db.users["mia_li_3668"]
    user.payment_methods["gift_card_9999999"] = GiftCard(
        id="gift_card_9999999",
        source="gift_card",
        amount=200.0,
    )

    cancel_resp = environment.get_response(cancel_reservation_call)
    assert not cancel_resp.error
    before = environment.tools.get_reservation_details("4WQ150").model_copy(deep=True)

    update_reservation_baggages_call.arguments["payment_id"] = "gift_card_9999999"
    bag_resp = environment.get_response(update_reservation_baggages_call)
    assert bag_resp.error
    assert "Cancelled reservation" in bag_resp.content
    assert user.payment_methods["gift_card_9999999"].amount == 200.0

    flight_resp = environment.get_response(update_reservation_flights_call)
    assert flight_resp.error
    assert "Cancelled reservation" in flight_resp.content

    pax_resp = environment.get_response(update_reservation_passengers_call)
    assert pax_resp.error
    assert "Cancelled reservation" in pax_resp.content

    after = environment.tools.get_reservation_details("4WQ150")
    assert after == before


def test_search_onestop_flight_overnight_and_date_rollover(environment: Environment):
    available = FlightDateStatusAvailable(
        status="available",
        available_seats={"basic_economy": 5, "economy": 5, "business": 5},
        prices={"basic_economy": 100, "economy": 150, "business": 400},
    )
    db = environment.tools.db
    db.flights["HAT901"] = Flight(
        flight_number="HAT901",
        origin="SFO",
        destination="ORD",
        scheduled_departure_time_est="20:00:00",
        scheduled_arrival_time_est="01:00:00+1",
        dates={
            "2024-05-01": available.model_copy(deep=True),
            "2024-05-16": available.model_copy(deep=True),
            "2024-05-31": available.model_copy(deep=True),
            "2024-12-31": available.model_copy(deep=True),
        },
    )
    db.flights["HAT902"] = Flight(
        flight_number="HAT902",
        origin="ORD",
        destination="BOS",
        scheduled_departure_time_est="01:00:00",
        scheduled_arrival_time_est="04:00:00",
        dates={
            "2024-05-02": available.model_copy(deep=True),
            "2024-05-17": available.model_copy(deep=True),
            "2024-06-01": available.model_copy(deep=True),
            "2025-01-01": available.model_copy(deep=True),
        },
    )
    db.flights["HAT903"] = Flight(
        flight_number="HAT903",
        origin="ORD",
        destination="BOS",
        scheduled_departure_time_est="00:30:00",
        scheduled_arrival_time_est="03:30:00",
        dates={
            "2024-05-02": available.model_copy(deep=True),
            "2024-05-17": available.model_copy(deep=True),
            "2024-06-01": available.model_copy(deep=True),
            "2025-01-01": available.model_copy(deep=True),
        },
    )

    for leg1_date, expected_leg2_date in [
        ("2024-05-01", "2024-05-02"),
        ("2024-05-16", "2024-05-17"),
        ("2024-05-31", "2024-06-01"),
        ("2024-12-31", "2025-01-01"),
    ]:
        resp = environment.get_response(
            ToolCall(
                id=f"onestop-{leg1_date}",
                name="search_onestop_flight",
                arguments={
                    "origin": "SFO",
                    "destination": "BOS",
                    "date": leg1_date,
                },
            )
        )
        assert not resp.error
        pairs = json.loads(resp.content)
        assert len(pairs) == 1
        leg1, leg2 = pairs[0]
        assert leg1["flight_number"] == "HAT901"
        assert leg1["date"] == leg1_date
        assert leg1["scheduled_arrival_time_est"] == "01:00:00+1"
        assert leg2["flight_number"] == "HAT902"
        assert leg2["date"] == expected_leg2_date
