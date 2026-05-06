import pika
import json
import logging as log
logging = log.getLogger(__name__)
log.getLogger("pika").setLevel(log.WARNING)

class RabbitMQProducer:
    def __init__(self, config):
        self.config = config
        self.host = config.get("host", "127.0.0.1")
        self.port = config.get("port", 5672)
        self.username = config.get("username", "guest")
        self.password = config.get("password", "guest")
        self.queue_name = config.get("queue_name", "vehicle_entries")
        
        self.connection = None
        self.channel = None
        self._connect()

    def _connect(self):
        try:
            credentials = pika.PlainCredentials(self.username, self.password)
            parameters = pika.ConnectionParameters(
                host=self.host,
                port=self.port,
                credentials=credentials,
                heartbeat=600,
                blocked_connection_timeout=300,
                socket_timeout=10,
                connection_attempts=3
            )
            self.connection = pika.BlockingConnection(parameters)
            self.channel = self.connection.channel()
            # Declare queue (Durable Quorum Queue as required)
            self.channel.queue_declare(
                queue=self.queue_name, 
                durable=True,
                arguments={'x-queue-type': 'quorum'}
            )
            logging.info(f"Connected to RabbitMQ at {self.host}:{self.port}, Queue: {self.queue_name}")
        except Exception as e:
            logging.error(f"Failed to connect to RabbitMQ: {e}")
            self.connection = None
            self.channel = None

    def publish(self, message):
        """Publishes a JSON message to the queue with automatic retry on connection failure."""
        for attempt in range(2):
            try:
                # 1. Ensure connection is healthy
                if not self.connection or not self.connection.is_open or not self.channel or not self.channel.is_open:
                    logging.warning(f"RabbitMQ connection lost (Attempt {attempt+1}/2). Reconnecting...")
                    self._connect()
                
                if not self.channel:
                    raise pika.exceptions.AMQPConnectionError("Failed to establish channel")

                # 2. Try to publish
                body = json.dumps(message)
                self.channel.basic_publish(
                    exchange='',
                    routing_key=self.queue_name,
                    body=body,
                    properties=pika.BasicProperties(
                        content_type='application/json',
                        delivery_mode=2  # Persistent
                    )
                )
                return True

            except (pika.exceptions.AMQPError, pika.exceptions.StreamLostError, pika.exceptions.ConnectionClosed, pika.exceptions.AMQPConnectionError) as e:
                logging.error(f"RabbitMQ publish failed (Attempt {attempt+1}/2): {e}")
                self.connection = None # Force reconnect on next loop
                if attempt == 1:
                    return False
            except Exception as e:
                logging.error(f"Unexpected RabbitMQ error: {e}")
                return False
        return False

    def close(self):
        if self.connection and not self.connection.is_closed:
            self.connection.close()