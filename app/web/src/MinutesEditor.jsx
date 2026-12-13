function EditorField({ id, label, type = "text", value, disabled, onChange }) {
  const Control = type === "textarea" ? "textarea" : "input";
  return (
    <div className="editor-field">
      <label htmlFor={id}>{label}</label>
      <Control
        id={id}
        type={type === "textarea" ? undefined : type}
        value={value ?? ""}
        disabled={disabled}
        onChange={(event) => onChange(event.target.value)}
      />
    </div>
  );
}

function ListSection({
  collection,
  title,
  itemLabel,
  addLabel,
  items,
  disabled,
  onChange,
}) {
  function updateItem(index, text) {
    onChange(items.map((item, itemIndex) => (
      itemIndex === index ? { ...item, text } : item
    )));
  }

  function removeItem(index) {
    onChange(items.filter((_, itemIndex) => itemIndex !== index));
  }

  return (
    <section className="editor-section" aria-labelledby={`${collection}-title`}>
      <div className="section-heading">
        <div>
          <p className="eyebrow">MEETING NOTES</p>
          <h3 id={`${collection}-title`}>{title}</h3>
        </div>
        <span className="section-count">{items.length}</span>
      </div>
      <div id={collection} className="editor-list">
        {items.map((item, index) => (
          <div className="editor-row" key={`${collection}-${index}`}>
            <EditorField
              id={`${collection}-${index}`}
              label={itemLabel}
              value={item.text}
              disabled={disabled}
              onChange={(text) => updateItem(index, text)}
            />
            <button
              className="button button-remove"
              type="button"
              disabled={disabled}
              onClick={() => removeItem(index)}
            >
              Remove {itemLabel.toLowerCase()}
            </button>
          </div>
        ))}
      </div>
      <button
        id={`add-${collection === "topics" ? "topic" : "decision"}`}
        className="button button-add"
        type="button"
        disabled={disabled}
        onClick={() => onChange([...items, { text: "", source_segment_ids: [] }])}
      >
        <span aria-hidden="true">+</span>
        {addLabel}
      </button>
    </section>
  );
}

export default function MinutesEditor({ minutes, stale, onChange }) {
  function updateAction(index, property, value) {
    onChange({
      ...minutes,
      action_items: minutes.action_items.map((item, itemIndex) => (
        itemIndex === index ? { ...item, [property]: value } : item
      )),
    });
  }

  return (
    <div className="minutes-editor">
      <div className="editor-section summary-section">
        <div className="section-heading">
          <div>
            <p className="eyebrow">THE BIG PICTURE</p>
            <h3>Summary</h3>
          </div>
        </div>
        <EditorField
          id="summary-text"
          label="Summary"
          type="textarea"
          value={minutes.summary}
          disabled={stale}
          onChange={(summary) => onChange({ ...minutes, summary })}
        />
      </div>

      <ListSection
        collection="topics"
        title="Topics"
        itemLabel="Topic"
        addLabel="Add topic"
        items={minutes.topics}
        disabled={stale}
        onChange={(topics) => onChange({ ...minutes, topics })}
      />

      <ListSection
        collection="decisions"
        title="Decisions"
        itemLabel="Decision"
        addLabel="Add decision"
        items={minutes.decisions}
        disabled={stale}
        onChange={(decisions) => onChange({ ...minutes, decisions })}
      />

      <section className="editor-section" aria-labelledby="actions-title">
        <div className="section-heading">
          <div>
            <p className="eyebrow">FOLLOW THROUGH</p>
            <h3 id="actions-title">Action items</h3>
          </div>
          <span className="section-count">{minutes.action_items.length}</span>
        </div>
        <p className="field-hint">
          Enter a deadline date only when its wording is an unambiguous absolute date.
        </p>
        <div id="action-items" className="editor-list">
          {minutes.action_items.map((item, index) => (
            <div className="editor-row action-row" key={`action-${index}`}>
              <EditorField
                id={`action-description-${index}`}
                label="Action"
                type="textarea"
                value={item.description}
                disabled={stale}
                onChange={(description) => updateAction(index, "description", description)}
              />
              <div className="action-details">
                <EditorField
                  id={`action-owner-${index}`}
                  label="Owner"
                  value={item.owner_name}
                  disabled={stale}
                  onChange={(owner) => updateAction(index, "owner_name", owner)}
                />
                <EditorField
                  id={`action-deadline-wording-${index}`}
                  label="Deadline wording"
                  value={item.deadline_text}
                  disabled={stale}
                  onChange={(wording) => updateAction(index, "deadline_text", wording)}
                />
                <EditorField
                  id={`action-deadline-date-${index}`}
                  label="Absolute date"
                  type="date"
                  value={item.deadline_date}
                  disabled={stale}
                  onChange={(date) => updateAction(index, "deadline_date", date || null)}
                />
              </div>
              <button
                className="button button-remove"
                type="button"
                disabled={stale}
                onClick={() => onChange({
                  ...minutes,
                  action_items: minutes.action_items.filter(
                    (_, itemIndex) => itemIndex !== index,
                  ),
                })}
              >
                Remove action item
              </button>
            </div>
          ))}
        </div>
        <button
          id="add-action"
          className="button button-add"
          type="button"
          disabled={stale}
          onClick={() => onChange({
            ...minutes,
            action_items: [
              ...minutes.action_items,
              {
                description: "",
                owner_name: null,
                owner_speaker_id: null,
                deadline_text: null,
                deadline_date: null,
                source_segment_ids: [],
              },
            ],
          })}
        >
          <span aria-hidden="true">+</span>
          Add action item
        </button>
      </section>
    </div>
  );
}
