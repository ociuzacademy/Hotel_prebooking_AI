"""Up-to-date facts added to the context at question time.

- Live details for the restaurants / dishes that retrieval found
  (stock left, average rating, latest reviews). These change too often to
  store in the vector database.
- The logged-in user's own bookings, orders and cart. These are private, so
  they are never put in the shared vector database. Each user only ever sees
  their own."""

from django.db.models import Avg, Count


def _rating_line(qs):
    stats = qs.aggregate(avg=Avg('ratings'), n=Count('id'))
    if not stats['n']:
        return 'No ratings yet.'
    return f"Average rating {stats['avg']:.1f} out of 5 from {stats['n']} review(s)."


def _recent_reviews(qs, limit=2):
    msgs = [f.msg.strip() for f in qs.order_by('-id')[:limit] if f.msg and f.msg.strip()]
    return ('Recent reviews: ' + ' | '.join(f'"{m}"' for m in msgs)) if msgs else ''


def live_details(documents):
    """Short live notes for each restaurant / dish in the retrieved documents."""
    from ..models import tbl_feedback, tbl_menu, tbl_menu_feedback, tbl_restaurant

    notes, seen = [], set()
    for doc in documents:
        meta = doc.metadata or {}
        if meta.get('type') == 'menu' and ('m', meta.get('menu_id')) not in seen:
            seen.add(('m', meta.get('menu_id')))
            m = tbl_menu.objects.filter(id=meta.get('menu_id')).select_related('restaurant_id').first()
            if not m:
                continue
            try:
                left = int(m.qnty)
                stock = f'{left} portion(s) left' if left > 0 else 'currently sold out'
            except (TypeError, ValueError):
                stock = 'stock not known'
            fb = tbl_menu_feedback.objects.filter(menu_id=m)
            notes.append(
                f'{m.foodcategory} at {m.restaurant_id.name}: price Rs. {m.price}, {stock}. '
                f'{_rating_line(fb)} {_recent_reviews(fb)}'.strip()
            )
        elif meta.get('type') == 'restaurant' and ('r', meta.get('restaurant_id')) not in seen:
            seen.add(('r', meta.get('restaurant_id')))
            r = tbl_restaurant.objects.filter(id=meta.get('restaurant_id'), status='approved').first()
            if not r:
                continue
            fb = tbl_feedback.objects.filter(restaurant_id=r)
            notes.append(f'{r.name} ({r.plc}): {_rating_line(fb)} {_recent_reviews(fb)}'.strip())
    return notes


def _booking_state(b):
    if b.booking_status == 'canceled':
        return 'cancelled by you'
    if b.status == 'confirmed':
        return 'confirmed by the restaurant'
    if b.status in ('canceled', 'cancel'):
        return 'cancelled by the restaurant'
    return 'waiting for the restaurant to confirm'


def user_context(user_id):
    """The logged-in user's own bookings, orders and cart, as plain text."""
    from ..models import tb_cart, tbl_booking, tbl_order, tbl_register, tbl_worker_status

    user = tbl_register.objects.filter(id=user_id, utype='user').first()
    if not user:
        return ''

    lines = [f'Name: {user.name}. Place: {user.plc or "not set"}.']

    bookings = tbl_booking.objects.filter(user_id=user).select_related('restaurant_id').order_by('-id')[:5]
    if bookings:
        lines.append('Table bookings (newest first):')
        for b in bookings:
            rest = b.restaurant_id.name if b.restaurant_id else 'Unknown restaurant'
            lines.append(f'- {rest} on {b.date} at {b.time} for {b.total_guest} guest(s): {_booking_state(b)}.')
    else:
        lines.append('Table bookings: none yet.')

    orders = tbl_order.objects.filter(user_id=user).select_related('menu_id', 'menu_id__restaurant_id').order_by('-id')[:5]
    if orders:
        lines.append('Food orders (newest first):')
        for o in orders:
            dish = o.menu_id.foodcategory if o.menu_id else 'item'
            rest = o.menu_id.restaurant_id.name if o.menu_id and o.menu_id.restaurant_id else ''
            if o.payment_status != 'paid':
                state = 'not paid yet'
            elif tbl_worker_status.objects.filter(order_id=o, work_status='Completed').exists():
                state = 'paid and completed'
            elif o.status == 'allocate':
                state = 'paid and being prepared by the restaurant staff'
            else:
                state = 'paid, waiting for the restaurant'
            lines.append(f'- {dish}{" from " + rest if rest else ""} on {o.date}: {state}.')
    else:
        lines.append('Food orders: none yet.')

    cart = tb_cart.objects.filter(user_id=user, status='pending').select_related('menu_id')
    if cart:
        total = 0
        for c in cart:
            try:
                total += int(c.total_price)
            except (TypeError, ValueError):
                pass
        items = ', '.join(f'{c.menu_id.foodcategory} x{c.qnty}' for c in cart if c.menu_id)
        lines.append(f'Cart (not paid yet): {items}. Total Rs. {total}.')
    else:
        lines.append('Cart: empty.')

    return '\n'.join(lines)
