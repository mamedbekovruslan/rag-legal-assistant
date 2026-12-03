"""Parser tests on small HTML snippets copied (shortened) from the real export of pravo.gov.ru.

Each test covers one rule from docs/specs/01-ingestion.md.
"""

import pytest

from app.ingest.parser import Article, ParseError, parse_html


def doc(*paragraphs: str) -> str:
    """Wrap paragraphs into a document with the same frame as the real export."""
    head = (
        '<p class="T">Трудовой кодекс Российской Федерации</p>'
        '<p class="I">Принят Государственной Думой&nbsp;&nbsp; 21&nbsp;декабря 2001&nbsp;года</p>'
        '<p class="C"><span class="mark">(В редакции федеральных законов '
        '<span class="cmd"></span>от&nbsp;24.07.2002&nbsp;№&nbsp;97-ФЗ)</span></p>'
        '<p class="T">ЧАСТЬ ПЕРВАЯ</p><p>&nbsp;</p>'
        '<p class="T">Раздел I. ОБЩИЕ ПОЛОЖЕНИЯ</p><p>&nbsp;</p>'
        '<p class="H">Глава 1. ОСНОВНЫЕ НАЧАЛА ТРУДОВОГО ЗАКОНОДАТЕЛЬСТВА</p><p>&nbsp;</p>'
    )
    tail = (
        "<p>&nbsp;</p>"
        '<p class="I">Президент Российской Федерации&nbsp;&nbsp;&nbsp; В.Путин</p>'
        "<p>Москва, Кремль</p><p>30&nbsp;декабря 2001&nbsp;года</p><p>№&nbsp;197-ФЗ</p>"
    )
    return "<html><body>" + head + "".join(paragraphs) + tail + "</body></html>"


def only(articles: list[Article]) -> Article:
    assert len(articles) == 1
    return articles[0]


def test_article_number_title_and_parts() -> None:
    article = only(
        parse_html(
            doc(
                '<p class="H">Статья 127. Реализация права на отпуск при увольнении работника</p>',
                "<p>&nbsp;</p>",
                "<p>При увольнении работнику выплачивается денежная компенсация.</p>",
                "<p>По письменному заявлению работника неиспользованные отпуска могут быть "
                "предоставлены ему с последующим увольнением.</p>",
            )
        )
    )
    assert article.number == "127"
    assert article.title == "Реализация права на отпуск при увольнении работника"
    assert article.repealed is False
    assert [p.number for p in article.parts] == [1, 2]
    assert article.parts[0].text == "При увольнении работнику выплачивается денежная компенсация."


def test_structure_is_attached_and_normalised() -> None:
    article = only(parse_html(doc('<p class="H">Статья 1. Цели</p>', "<p>Текст.</p>")))
    assert article.code_part == "Часть первая"
    assert article.section == "Раздел I. Общие положения"
    assert article.chapter == "Глава 1. Основные начала трудового законодательства"


def test_amendment_marks_are_removed_from_text() -> None:
    article = only(
        parse_html(
            doc(
                '<p class="H">Статья 5. Название</p>',
                '<p>Порядок осуществления <span class="ed">контроля (надзора)</span>.'
                '<span class="mark">&nbsp;(В редакции Федерального закона <span class="cmd"></span>'
                "<span>от&nbsp;30.06.2006&nbsp;№&nbsp;90-ФЗ)</span></span></p>",
                '<p><span class="mark">(Статья в редакции Федерального закона '
                '<span class="cmd"></span>от&nbsp;30.06.2006&nbsp;№&nbsp;90-ФЗ)</span></p>',
            )
        )
    )
    assert [p.text for p in article.parts] == ["Порядок осуществления контроля (надзора)."]


def test_link_text_inside_cmd_span_is_kept() -> None:
    article = only(
        parse_html(
            doc(
                '<p class="H">Статья 10. Название</p>',
                '<p>В соответствии с <span class="cmd">Конституцией Российской Федерации</span>'
                ".</p>",
            )
        )
    )
    assert article.parts[0].text == "В соответствии с Конституцией Российской Федерации."


def test_superscript_article_number() -> None:
    article = only(
        parse_html(
            doc(
                '<p class="H"><span class="ed">Статья 22<span class="W9">2</span>. '
                "Порядок введения электронного документооборота</span></p>",
                "<p>Текст.</p>",
            )
        )
    )
    assert article.number == "22.2"
    assert article.title == "Порядок введения электронного документооборота"


def test_superscript_number_with_dash() -> None:
    article = only(
        parse_html(
            doc(
                '<p class="H">Статья 341<span class="W9">1</span>-1. Организации</p>',
                "<p>Текст.</p>",
            )
        )
    )
    assert article.number == "341.1-1"
    assert article.sort_key == (341, 1, 1)


def test_superscript_chapter_number() -> None:
    article = only(
        parse_html(
            doc(
                '<p class="H">ГЛАВА 36<span class="W9">1</span>. '
                "РАССЛЕДОВАНИЕ НЕСЧАСТНЫХ СЛУЧАЕВ</p>",
                '<p class="H">Статья 227. Название</p>',
                "<p>Текст.</p>",
            )
        )
    )
    assert article.chapter == "Глава 36.1. Расследование несчастных случаев"


def test_numbered_list_items_belong_to_their_part() -> None:
    article = only(
        parse_html(
            doc(
                '<p class="H">Статья 81. Расторжение трудового договора</p>',
                "<p>Трудовой договор может быть расторгнут работодателем в случаях:</p>",
                "<p>1) ликвидации организации;</p>",
                "<p>2) сокращения численности работников;</p>",
                "<p>а) вследствие недостаточной квалификации;</p>",
                "<p>3) неоднократного неисполнения работником трудовых обязанностей.</p>",
                "<p>Увольнение по основанию, предусмотренному пунктом 2, допускается.</p>",
            )
        )
    )
    assert len(article.parts) == 2
    assert article.parts[0].text.startswith("Трудовой договор может быть расторгнут")
    assert article.parts[0].text.endswith("трудовых обязанностей.")
    assert "\n2) сокращения" in article.parts[0].text
    assert article.parts[1].number == 2


def test_unnumbered_list_after_colon_belongs_to_its_part() -> None:
    article = only(
        parse_html(
            doc(
                '<p class="H">Статья 21. Основные права и обязанности работника</p>',
                "<p>Работник имеет право на:</p>",
                "<p>заключение, изменение и расторжение трудового договора;</p>",
                "<p>предоставление ему работы, обусловленной трудовым договором.</p>",
                "<p>Работник обязан:</p>",
                "<p>добросовестно исполнять свои трудовые обязанности.</p>",
            )
        )
    )
    assert [p.number for p in article.parts] == [1, 2]
    assert article.parts[1].text == (
        "Работник обязан:\nдобросовестно исполнять свои трудовые обязанности."
    )


def test_repealed_part_keeps_its_number() -> None:
    article = only(
        parse_html(
            doc(
                '<p class="H">Статья 59. Срочный трудовой договор</p>',
                "<p>Первая часть.</p>",
                '<p><span class="mark">Часть. (Утратила силу&nbsp;- Федеральный закон '
                '<span class="cmd"></span>от&nbsp;30.06.2006&nbsp;№&nbsp;90-ФЗ)</span></p>',
                "<p>Третья часть.</p>",
            )
        )
    )
    assert [(p.number, p.repealed, p.text) for p in article.parts] == [
        (1, False, "Первая часть."),
        (2, True, ""),
        (3, False, "Третья часть."),
    ]


def test_repealed_paragraph_and_item_do_not_create_parts() -> None:
    article = only(
        parse_html(
            doc(
                '<p class="H">Статья 64. Гарантии</p>',
                "<p>Запрещается:</p>",
                '<p><span class="mark">абзац; (Утратил силу&nbsp;- Федеральный закон '
                '<span class="cmd"></span>от&nbsp;30.06.2006&nbsp;№&nbsp;90-ФЗ)</span></p>',
                '<p>12)<span class="mark"> (Пункт утратил силу&nbsp;- Федеральный закон '
                '<span class="cmd"></span>от&nbsp;30.06.2006&nbsp;№&nbsp;90-ФЗ)</span></p>',
                "<p>отказывать в заключении трудового договора.</p>",
            )
        )
    )
    assert len(article.parts) == 1
    assert article.parts[0].text == "Запрещается:\nотказывать в заключении трудового договора."


def test_repealed_article() -> None:
    articles = parse_html(
        doc(
            '<p class="H">Статья 7. </p>',
            '<p class="H"><span class="mark">(Статья утратила силу&nbsp;- Федеральный закон '
            '<span class="cmd"></span>от&nbsp;30.06.2006&nbsp;№&nbsp;90-ФЗ)</span></p>',
            "<p>&nbsp;</p>",
            '<p class="H">Статья 8. Локальные нормативные акты</p>',
            "<p>Текст.</p>",
        )
    )
    assert [(a.number, a.repealed, a.title, len(a.parts)) for a in articles] == [
        ("7", True, "", 0),
        ("8", False, "Локальные нормативные акты", 1),
    ]


def test_amendment_note_headings_do_not_break_structure() -> None:
    articles = parse_html(
        doc(
            '<p class="H">Глава 50<span class="W9">1</span>. Особенности регулирования труда</p>',
            '<p class="H"><span class="mark">(Дополнение главой&nbsp;- Федеральный закон '
            '<span class="cmd"></span>от&nbsp;01.12.2014&nbsp;№&nbsp;409-ФЗ)</span></p>',
            '<p class="I"><span class="mark">(Наименование в редакции Федерального закона '
            '<span class="cmd"></span>от&nbsp;30.06.2006&nbsp;№&nbsp;90-ФЗ)</span></p>',
            '<p class="H">Статья 327<span class="W9">1</span>. Общие положения</p>',
            "<p>Текст.</p>",
        )
    )
    article = only(articles)
    assert article.chapter == "Глава 50.1. Особенности регулирования труда"
    assert article.parts[0].text == "Текст."


def test_signature_after_last_article_is_not_part_of_it() -> None:
    article = only(parse_html(doc('<p class="H">Статья 424. Применение</p>', "<p>Текст.</p>")))
    assert [p.text for p in article.parts] == ["Текст."]


def test_whitespace_is_normalised() -> None:
    article = only(
        parse_html(
            doc(
                '<p class="H">Статья 2.&nbsp; Принципы </p>',
                "<p>от&nbsp;30&nbsp;декабря   2001\n года</p>",
            )
        )
    )
    assert article.title == "Принципы"
    assert article.parts[0].text == "от 30 декабря 2001 года"


def test_article_without_text_and_without_repeal_note_is_an_error() -> None:
    with pytest.raises(ParseError, match="Статья 9"):
        parse_html(doc('<p class="H">Статья 9. Название</p>'))


def test_duplicate_article_number_is_an_error() -> None:
    with pytest.raises(ParseError, match="duplicate"):
        parse_html(
            doc(
                '<p class="H">Статья 3. А</p>',
                "<p>Текст.</p>",
                '<p class="H">Статья 3. Б</p>',
                "<p>Текст.</p>",
            )
        )
