extends Node3D

const PALETTE := [Color("#579dea"), Color("#ed9961"), Color("#55bd96"), Color("#b991ec")]
const FRAME_LAYOUT := "xyz_qw_qx_qy_qz"

var location := ""
var mesh_file := ""
var frames: Array = []
var actor_bodies: Dictionary = {}
var last_tick := -1
var index := 0
var playhead := 0.0
var playing := false
var socket: WebSocketPeer
var retry_at := 0.0
var live_run := ""
var terminal := false
var status: Label
var play: Button
var loop: CheckButton
var timeline: HSlider
var camera: Camera3D
var focus := Vector3(0, 0.7, 0)
var angle := 0.55
var distance := 4.5


func _ready() -> void:
	_make_world()
	_make_controls()
	var args := OS.get_cmdline_user_args()
	if args.size() < 2 or args[0] != "--source":
		status.text = "Pass --source with a replay file or local WebSocket URL."
		return
	location = args[1]
	if args.size() == 4 and args[2] == "--g1-glb":
		mesh_file = args[3]
	elif args.size() != 2:
		status.text = "Expected optional --g1-glb followed by a model file."
		return
	if location.begins_with("ws://127.0.0.1:"):
		status.text = "Waiting for simulation"
	elif location.contains("://"):
		status.text = "Only local WebSocket URLs are accepted."
		location = ""
	else:
		_open_replay()


func _header(value: Variant, schema: String) -> bool:
	return (
		value is Dictionary
		and value.get("schema") == schema
		and value.get("coordinates") == "right_handed_z_up_metres"
		and value.get("pose_layout") == FRAME_LAYOUT
	)


func _valid_frame(value: Variant) -> bool:
	if not value is Dictionary or not value.get("actors") is Dictionary:
		return false
	if not _number(value.get("tick")) or not _number(value.get("time_s")):
		return false
	if value.tick < 0 or int(value.tick) != value.tick or value.time_s < 0:
		return false
	for actor: Variant in value.actors.values():
		if not actor is Dictionary:
			return false
		var poses: Variant = actor.get("body_poses")
		if poses == null:
			continue
		if not poses is Dictionary:
			return false
		for pose: Variant in poses.values():
			if not pose is Array or pose.size() != 7 or not pose.all(_number):
				return false
			var norm := Quaternion(pose[4], pose[5], pose[6], pose[3]).length_squared()
			if norm < 1e-12:
				return false
	return true


func _number(value: Variant) -> bool:
	return (value is float or value is int) and is_finite(float(value))


func _open_replay() -> void:
	if not FileAccess.file_exists(location):
		status.text = "Replay file unavailable"
		return
	var content: Variant = JSON.parse_string(FileAccess.get_file_as_string(location))
	if not _header(content, "interactionbench.replay.v1"):
		status.text = "Unsupported replay file"
		return
	var samples: Variant = content.get("frames")
	if not samples is Array or samples.is_empty():
		status.text = "The replay has no samples"
		return
	var tick_before := -1
	var time_before := -1.0
	for sample: Variant in samples:
		if not _valid_frame(sample) or sample.tick <= tick_before or sample.time_s <= time_before:
			status.text = "Invalid replay sample sequence"
			return
		tick_before = int(sample.tick)
		time_before = float(sample.time_s)
	frames = samples
	timeline.max_value = float(frames.back().time_s)
	play.disabled = frames.size() < 2
	loop.disabled = frames.size() < 2
	timeline.editable = frames.size() > 1
	_seek(float(frames[0].time_s))


func _process(delta: float) -> void:
	if location.begins_with("ws://127.0.0.1:") and not terminal:
		_poll_live()
	if not playing:
		return
	var end := float(frames.back().time_s)
	var next := playhead + delta
	if next >= end:
		next = fmod(next, end) if loop.button_pressed and end > 0 else end
		if not loop.button_pressed:
			_set_playing(false)
	_seek(next)


func _poll_live() -> void:
	if socket == null:
		var now := Time.get_ticks_msec() / 1000.0
		if now < retry_at:
			return
		socket = WebSocketPeer.new()
		retry_at = now + 0.4
		if socket.connect_to_url(location) != OK:
			socket = null
			return
	socket.poll()
	while socket.get_available_packet_count() > 0:
		var message: Variant = JSON.parse_string(socket.get_packet().get_string_from_utf8())
		if not _header(message, "interactionbench.live.v1"):
			continue
		var run := str(message.get("run_id", ""))
		if run.is_empty() or (not live_run.is_empty() and run != live_run):
			continue
		if message.get("type") == "frame":
			var sample: Variant = message.get("frame")
			if _valid_frame(sample) and int(sample.tick) > last_tick:
				live_run = run
				_draw_sample(sample)
				status.text = "%s   %.2f s   tick %d" % [run, sample.time_s, last_tick]
		elif message.get("type") == "terminal":
			terminal = true
			var outcome := str(message.get("execution_status", "unknown"))
			status.text = "%s   %s   final tick %s" % [run, outcome, message.get("last_verified_tick")]
	if socket.get_ready_state() == WebSocketPeer.STATE_CLOSED:
		socket = null
		if not live_run.is_empty() and not terminal:
			terminal = true
			status.text = "%s   viewer disconnected at tick %d" % [live_run, last_tick]


func _seek(time: float) -> void:
	if frames.is_empty():
		return
	playhead = clampf(time, float(frames[0].time_s), float(frames.back().time_s))
	var low := 0
	var high := frames.size()
	while low < high:
		var middle := (low + high) >> 1
		if float(frames[middle].time_s) <= playhead:
			low = middle + 1
		else:
			high = middle
	index = maxi(0, low - 1)
	_draw_sample(frames[index])
	timeline.set_value_no_signal(playhead)
	status.text = "Replay   %.2f / %.2f s   tick %d" % [
		playhead, float(frames.back().time_s), last_tick
	]


func _set_playing(value: bool) -> void:
	if value and index == frames.size() - 1:
		_seek(float(frames[0].time_s))
	playing = value
	play.text = "Pause" if value else "Play"


func _draw_sample(sample: Dictionary) -> void:
	for name: String in sample.actors:
		var poses: Variant = sample.actors[name].get("body_poses")
		if poses == null:
			continue
		if not actor_bodies.has(name):
			actor_bodies[name] = _make_actor(poses)
		for body: String in poses:
			if not actor_bodies[name].has(body):
				continue
			var p: Array = poses[body]
			var position := Vector3(p[0], p[2], -p[1])
			var rotation := Quaternion(p[4], p[6], -p[5], p[3]).normalized()
			for node: Node3D in actor_bodies[name][body]:
				node.global_transform = Transform3D(Basis(rotation), position)
	if last_tick < 0:
		_frame_view()
	last_tick = int(sample.tick)


func _make_actor(poses: Dictionary) -> Dictionary:
	var color: Color = PALETTE[actor_bodies.size() % PALETTE.size()]
	var nodes := {}
	if not mesh_file.is_empty():
		var model := GLTFDocument.new()
		var state := GLTFState.new()
		if model.append_from_file(mesh_file, state) == OK:
			var scene := model.generate_scene(state)
			if scene != null:
				add_child(scene)
				_collect_meshes(scene, poses, nodes)
	for body: String in poses:
		if nodes.has(body):
			continue
		var marker := MeshInstance3D.new()
		var sphere := SphereMesh.new()
		sphere.radius = 0.052
		sphere.height = 0.104
		marker.mesh = sphere
		var material := StandardMaterial3D.new()
		material.albedo_color = color
		marker.material_override = material
		add_child(marker)
		nodes[body] = [marker]
	return nodes


func _collect_meshes(node: Node, poses: Dictionary, nodes: Dictionary) -> void:
	var name_string := str(node.name)
	var body := name_string.get_slice("__visual", 0)
	if node is MeshInstance3D:
		if name_string.contains("__visual") and poses.has(body):
			if not nodes.has(body):
				nodes[body] = []
			nodes[body].append(node)
		else:
			node.visible = false
	for child: Node in node.get_children():
		_collect_meshes(child, poses, nodes)


func _frame_view() -> void:
	var points: Array[Vector3] = []
	for actor: Dictionary in actor_bodies.values():
		for items: Array in actor.values():
			points.append(items[0].global_position)
	if points.is_empty():
		return
	var box := AABB(points[0], Vector3.ZERO)
	for point: Vector3 in points:
		box = box.expand(point)
	focus = box.get_center()
	distance = maxf(2.7, box.size.length() * 1.55)
	_position_camera()


func _position_camera() -> void:
	var offset := Vector3(sin(angle), 0.48, cos(angle)).normalized() * distance
	camera.look_at_from_position(focus + offset, focus, Vector3.UP)


func _unhandled_input(event: InputEvent) -> void:
	if event is InputEventMouseMotion and event.button_mask & MOUSE_BUTTON_MASK_LEFT:
		angle -= event.relative.x * 0.009
		_position_camera()
	elif event is InputEventMouseButton and event.pressed:
		if event.button_index == MOUSE_BUTTON_WHEEL_UP:
			distance = maxf(0.35, distance * 0.88)
		elif event.button_index == MOUSE_BUTTON_WHEEL_DOWN:
			distance *= 1.14
		_position_camera()
	elif event is InputEventKey and event.pressed and not event.echo:
		if event.keycode == KEY_F:
			_frame_view()
		elif not frames.is_empty():
			if event.keycode == KEY_SPACE:
				_set_playing(not playing)
			elif event.keycode == KEY_RIGHT or event.keycode == KEY_LEFT:
				_set_playing(false)
				var direction := 1 if event.keycode == KEY_RIGHT else -1
				_seek(float(frames[clampi(index + direction, 0, frames.size() - 1)].time_s))


func _make_world() -> void:
	var world := WorldEnvironment.new()
	world.environment = Environment.new()
	world.environment.background_mode = Environment.BG_COLOR
	world.environment.background_color = Color("#192234")
	world.environment.ambient_light_source = Environment.AMBIENT_SOURCE_COLOR
	world.environment.ambient_light_color = Color("#c1d5f2")
	world.environment.ambient_light_energy = 0.7
	add_child(world)
	var sun := DirectionalLight3D.new()
	sun.rotation = Vector3(-0.9, 0.6, 0)
	add_child(sun)
	var floor_mesh := MeshInstance3D.new()
	var plane := PlaneMesh.new()
	plane.size = Vector2(50, 50)
	floor_mesh.mesh = plane
	var floor_material := StandardMaterial3D.new()
	floor_material.albedo_color = Color("#344054")
	floor_mesh.material_override = floor_material
	add_child(floor_mesh)
	camera = Camera3D.new()
	add_child(camera)
	_position_camera()


func _make_controls() -> void:
	var overlay := CanvasLayer.new()
	add_child(overlay)
	var panel := VBoxContainer.new()
	panel.set_anchors_and_offsets_preset(Control.PRESET_TOP_WIDE, Control.PRESET_MODE_MINSIZE, 16)
	overlay.add_child(panel)
	status = Label.new()
	status.text = "InteractionBench"
	panel.add_child(status)
	var row := HBoxContainer.new()
	panel.add_child(row)
	play = Button.new()
	play.text = "Play"
	play.disabled = true
	play.pressed.connect(func() -> void: _set_playing(not playing))
	row.add_child(play)
	loop = CheckButton.new()
	loop.text = "Loop"
	loop.disabled = true
	row.add_child(loop)
	timeline = HSlider.new()
	timeline.step = 0.0
	timeline.editable = false
	timeline.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	timeline.value_changed.connect(_seek)
	row.add_child(timeline)
