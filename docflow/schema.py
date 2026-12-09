from pydantic import BaseModel


class Item(BaseModel):
    name: str
    quantity: str | None = None
    price: str | None = None


class Receipt(BaseModel):
    items: list[Item] = []
    subtotal: str | None = None
    tax: str | None = None
    total: str | None = None


if __name__ == "__main__":
    good = Receipt(items=[Item(name="Hot Tea", quantity="2 x", price="44,000")], total="44,000")
    print(good)

    bad = Receipt(items=[Item(name=500)])