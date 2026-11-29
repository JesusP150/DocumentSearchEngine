"""Original synthetic demo content. This is a smoke-test corpus, not research data."""

import pymupdf

DEMO = {
    "Academic Policies.pdf": [
        (
            "Coursework and deadlines",
            "Assignments submitted after the deadline receive a ten percent deduction per day. "
            "Submissions are accepted for up to three days after the due date. Extensions may be granted "
            "when a student contacts the instructor before the deadline. These are fictional demonstration policies.",
        ),
        (
            "Examinations and assessment",
            "A missed examination may be rescheduled after an approved absence. "
            "Students must notify the instructor within forty-eight hours and provide documentation. "
            "Final grades combine coursework, examinations, and the project presentation.",
        ),
    ],
    "Library Services.pdf": [
        (
            "Borrowing and renewals",
            "Undergraduate students may borrow books for twenty-one days. "
            "Books can be renewed twice unless another reader has placed a hold. "
            "Electronic journals are available through the library website.",
        ),
        (
            "Study rooms and opening hours",
            "Group study rooms can be reserved for two hours at a time. "
            "Reservations are made online using a student account. The library opens at eight in the morning "
            "on weekdays and closes at ten in the evening. Weekend hours are shorter.",
        ),
    ],
    "Campus Sustainability.pdf": [
        (
            "Recycling and waste",
            "Clean paper, cardboard, and empty metal containers belong in recycling bins. "
            "Food scraps should be placed in the compost collection. Batteries and electronic equipment "
            "must be taken to the specialist collection point rather than general waste.",
        ),
        (
            "Travel and energy",
            "A free campus shuttle connects the main buildings and residence halls. "
            "Bicycle parking is available near each entrance. Energy-saving measures include LED lighting "
            "and automatically reducing heating in unused rooms.",
        ),
    ],
}


def demo_pdfs():
    for filename, pages in DEMO.items():
        with pymupdf.open() as doc:
            for index, (title, text) in enumerate(pages, 1):
                page = doc.new_page(width=595, height=842)
                page.insert_text(
                    (50, 60),
                    "SYNTHETIC DEMONSTRATION DOCUMENT",
                    fontsize=9,
                    color=(0.3, 0.4, 0.5),
                )
                page.insert_text((50, 110), title, fontsize=22)
                page.insert_textbox(
                    pymupdf.Rect(50, 150, 545, 650), text, fontsize=13, lineheight=1.6
                )
                page.insert_text(
                    (50, 790),
                    f"Page {index} | Fictional data for application testing",
                    fontsize=9,
                )
            yield filename, doc.tobytes(deflate=True, no_new_id=True)
